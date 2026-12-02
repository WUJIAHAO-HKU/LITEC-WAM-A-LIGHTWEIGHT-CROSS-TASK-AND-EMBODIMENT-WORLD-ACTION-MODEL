"""Supervised initial model closed-loop qualification; NOT trajectory replay.

Default is dry/read-only. Qualification retains its original short envelope.
Explicit teleop-direct mode uses shared absolute-goal transport, an empirical
admission profile, and a maximum 180-second supervised deadline. It does not
promote model metadata or weaken joint-domain/freshness/thermal checks.
ESC or a STOP file requests stop. Physical power stop remains necessary if
the USB driver, servo firmware or host fails.
"""
import argparse
from collections import deque
import ctypes
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent/'training'))
from tape_local_policy import LocalTapePolicy
from bimanual_recording import CameraWorker
from safe_relative_joint import assert_unchanged_ports, check_bus
from tape_model_control import ProposalGuard, StopWatchdog
from tape_async_recorder import DualRecorder
from tape_observation_timing import wait_for_sample, validate_live_history, validate_action_freshness, wait_for_new_camera_pair
from tape_observation_timing import wait_for_prearm_camera_pair
from tape_observation_timing import refresh_captures_at_anchor, DeliveryMissCounter
from tape_verified_stop import SIDES, JOINTS, close_followers
from task_thermal_preflight import check_start_temperatures
from tape_camera_binding import load_camera_binding, verify_camera_binding, check_camera_warmup
from action_execution_trace import action_comparison, write_timing
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from direct_goal_execution import write_side_goals
from tape_action_chunk import ActionPrefix, review_cached_prefix, review_prefix_delivery_budget
from tape_delivery import observation_deadline, dispatch_pair, PAIR_RESERVE_S
from robot_motion_interlock import assert_motion_allowed, latch_stop_failure
from tape_cycle_log import CycleLog
from tape_pipeline_schedule import PipelineSchedule
from tape_interrupt_stop import DeferredInterruptStop
from tape_prearm_history import PrearmHistoryGate


def read_pose(buses, armed=False, timing_out=None):
    q = []
    for side in SIDES:
        bus = buses[side]
        read_started = time.monotonic()
        raw = bus.sync_read('Present_Position', normalize=False, num_retry=0)
        read_completed = time.monotonic()
        for joint in JOINTS:
            cal = bus.calibration[joint]
            if not cal.range_min <= raw[joint] <= cal.range_max:
                raise RuntimeError(f'{side}/{joint}: raw feedback outside calibrated range')
        torque = bus.sync_read('Torque_Enable', normalize=False, num_retry=0)
        if any(torque[j] not in (0,1) or (armed is not None and torque[j] != int(armed)) for j in JOINTS):
            raise RuntimeError(f'{side}: unexpected torque state {torque}')
        # Normalize the EXACT packet whose raw limits were just checked.
        # A second bus read both costs latency and checks a different pose.
        normalized = bus._normalize({bus.motors[j].id:raw[j] for j in JOINTS})
        native = {j:normalized[bus.motors[j].id] for j in JOINTS}
        if timing_out is not None:
            timing_out[side] = {'read_started_monotonic':read_started,
                                'read_completed_monotonic':read_completed,
                                'host_read_duration_s':read_completed-read_started}
        q.extend(float(native[j]) for j in JOINTS)
    return ProposalGuard.pose(q)


def temperatures(buses):
    return {side: bus.sync_read('Present_Temperature', normalize=False, num_retry=0)
            for side, bus in buses.items()}


def check_servo_health(buses, armed, body_joint=None):
    """Unicast reads validate servo error bits, unlike this SDK's GroupSyncRead.

    GroupSyncRead.rxPacket discards the third readRx return value (servo error).
    Keep fast pose reads but periodically check acknowledged status packets too.
    Call before image acquisition so this work does not age a pending proposal.
    The control loop checks both grippers every tick and rotates the five body
    joints over five ticks, avoiding a twelve-read timing spike.
    """
    if body_joint is not None and body_joint not in JOINTS[:5]:
        raise ValueError('Invalid rotating body joint')
    checked=JOINTS if body_joint is None else (body_joint,'gripper')
    for side in SIDES:
        for joint in checked:
            value=buses[side].read('Torque_Enable',joint,normalize=False,num_retry=0)
            if value != int(armed):
                raise RuntimeError(f'{side}/{joint}: unicast torque-state mismatch')


def arm_seeded(buses, pose, torque_limit, watch):
    """Current-position seeding MAY itself enable this rig's servo firmware.

    Verified on the left wrist: writing unchanged Goal_Position toggles torque
    0->1 without an explicit Torque_Enable command. Protect the entire write
    transaction and bound movement, then explicitly verify all twelve joints.
    """
    # Treat ANY target write as potentially energizing hardware. Some firmware
    # revisions can react to Goal_Position even without an explicit enable call.
    # Thus a failed seed must take the same verified shutdown path as arming.
    watch.enable_attempted = True
    watch.pulse()
    for side, values in zip(SIDES, pose.reshape(2, 6)):
        bus = buses[side]
        maximum = bus.read('Max_Torque_Limit', 'gripper', normalize=False, num_retry=0)
        if not 1 <= torque_limit <= maximum:
            raise RuntimeError('Gripper torque limit exceeds firmware ceiling')
        bus.write('Torque_Limit','gripper',torque_limit,normalize=False,num_retry=0)
        bus.sync_write('Goal_Position', dict(zip(JOINTS, values)), num_retry=0)
        bus.write('Torque_Limit','gripper',torque_limit,normalize=False,num_retry=0)
        actual = bus.sync_read('Goal_Position', num_retry=0)
        if max(abs(actual[j]-v) for j, v in zip(JOINTS, values)) > .5:
            raise RuntimeError('Seeded goal readback mismatch; no enable permitted')
        watch.pulse()
    # Recheck state after seeding to catch operator movement before torque enable.
    if np.max(np.abs(read_pose(buses,armed=None)-pose)) > .5:
        raise RuntimeError('Arms moved during goal seeding')
    for side in SIDES:
        bus = buses[side]
        for joint in JOINTS:
            watch.check()
            if joint == 'gripper':
                bus.write('Torque_Limit', joint, torque_limit, normalize=False, num_retry=0)
            if bus.read('Torque_Enable',joint,normalize=False,num_retry=0) == 0:
                bus.enable_torque(joint, num_retry=0)
            if joint == 'gripper':
                # Firmware can reload this RAM register on torque enable.
                bus.write('Torque_Limit', joint, torque_limit, normalize=False, num_retry=0)
                if bus.read('Torque_Limit', joint, normalize=False, num_retry=0) != torque_limit:
                    raise RuntimeError('Gripper torque ceiling readback mismatch')
            if bus.read('Torque_Enable', joint, normalize=False, num_retry=0) != 1:
                raise RuntimeError('Torque enable readback failed')
            watch.pulse()
    if np.max(np.abs(read_pose(buses, armed=True)-pose)) > 2.:
        raise RuntimeError('Unexpected motion while arming')


def main(*, interrupts=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--seconds', type=float, default=5.)
    parser.add_argument('--camera-binding', type=Path, default=Path('tape_camera_binding.json'))
    parser.add_argument('--candidate-parent', type=Path)
    parser.add_argument('--candidate-base', type=Path)
    parser.add_argument('--dry-cycles',type=int,default=1,help='Number of accepted read-only proposals; timing deferrals logged separately, no arming')
    parser.add_argument('--control-mode',choices=('qualification','teleop-direct'),default='qualification')
    parser.add_argument('--execution-profile',type=Path)
    parser.add_argument('--exec-steps',type=int,choices=(1,2,4,8),default=1,
                        help='Maximum prefix length; cached actions are rechecked with fresh inference before delivery')
    args = parser.parse_args()
    if args.execute:assert_motion_allowed()
    direct_mode=args.control_mode=='teleop-direct'
    if args.exec_steps > 1 and not direct_mode:
        parser.error('exec-steps > 1 requires teleop-direct mode')
    prefix=ActionPrefix(args.exec_steps)
    schedule=PipelineSchedule()
    dry_slots={}
    command_slots={}
    # Full-task direct runs may span the original multi-minute demonstrations.
    # This changes only the outer timeout; all per-command guards remain active.
    if not 0 < args.seconds <= (180. if direct_mode else 8.):
        parser.error('Invalid bounded trial duration')
    candidate_trial = args.candidate_parent is not None
    if not 1<=args.dry_cycles<=40 or (args.execute and args.dry_cycles!=1):
        parser.error('dry-cycles must be 1--40 and cannot be combined with execute')
    if candidate_trial != (args.candidate_base is not None):
        parser.error('Candidate requires both verified parent and base')
    if direct_mode and (not candidate_trial or args.execution_profile is None):
        parser.error('Direct mode requires the candidate and an explicit demonstration profile')
    if candidate_trial and not direct_mode and args.seconds > 2.:
        parser.error('Candidate supervised trial is limited to two seconds and six command cycles')
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path('config.json').read_text())
    camera_binding = load_camera_binding(args.camera_binding)
    (args.output/'camera_binding.json').write_text(json.dumps(camera_binding, indent=2))
    buses = {}; cameras = {}; watch = None; policy = None
    frames = 0; commands = 0; dry_cycles = 0; armed = False; failure = None
    recorder = None; shutdown = {}; final_pose = None
    pending_delivery_events=[]
    log = (args.output/'control.jsonl').open('x', buffering=1)
    cycle_log = CycleLog(log)
    save = cycle_log.save
    def escape():
        return (bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000)
                or (args.output/'STOP').exists()
                or bool(interrupts and interrupts.requested))
    try:
        guard_type = ProposalGuard
        if candidate_trial:
            from tape_candidate_trial_adapter import CandidateTrialPolicy, SmallMotionGuard
            policy = CandidateTrialPolicy(args.checkpoint, args.candidate_parent, args.candidate_base)
            guard_type = SmallMotionGuard
        else:
            policy = LocalTapePolicy(args.checkpoint, threads=6)
        if direct_mode:
            from tape_direct_control import DirectModelGoalGuard
            execution_profile=json.loads(args.execution_profile.read_text(encoding='utf-8'))
            guard_type=lambda initial,gripper_config:DirectModelGoalGuard(initial,gripper_config,execution_profile)
        (args.output/'model_ready.json').write_text(json.dumps(policy.ready, indent=2))
        for side in SIDES:
            if interrupts:interrupts.check()
            assert_unchanged_ports(config, side)
            follower = SO101Follower(SO101FollowerConfig(port=config['follower_'+side],
                id=config['follower_id']+'_'+side, cameras={}))
            buses[side] = follower.bus
            follower.bus.connect()
            check_bus(follower.bus, 'follower_'+side, raw_tolerance=0)
        thermal = temperatures(buses)
        limits = {s: b.sync_read('Max_Temperature_Limit', normalize=False, num_retry=0) for s, b in buses.items()}
        check_start_temperatures(thermal, limits)
        initial = read_pose(buses)
        save({'event':'initial_readonly', 'pose':initial.tolist(), 'temperatures':thermal,
              'physical_views':camera_binding, 'execute_requested':args.execute})
        guard = guard_type(initial, config['autonomous_gripper'])
        watch = StopWatchdog(buses, key_pressed=escape, stop_reason='Operator requested stop (ESC / Ctrl+C / STOP file)')
        watch.thread.start()
        recorder = DualRecorder(args.output)
        for role, spec in camera_binding.items():
            camera = CameraWorker(spec['index'], 640, 480, 15, backend=cv2.CAP_DSHOW,reconnect=False,
                                  history_size=32 if candidate_trial else 0)
            cameras[role] = camera; camera.start()
        deadline = time.monotonic()+12
        while True:
            watch.check()
            recorder.check()
            try:
                check_camera_warmup(cameras)
                break
            except RuntimeError:
                if time.monotonic() > deadline: raise
                time.sleep(.03)
        verify_camera_binding(camera_binding)
        history_size = 16 if candidate_trial else 5
        history = deque(maxlen=history_size); view_history = {r:deque(maxlen=history_size) for r in cameras}
        last_sequence = {r:-1 for r in cameras}
        start = time.monotonic(); sample = 0; armed_at = None
        prearm_history = PrearmHistoryGate(start)
        camera_history_after=0.
        camera_history_sequences={r:-1 for r in cameras}
        delivery_misses = DeliveryMissCounter()
        def record_expired_prefix(slot, reason, phase, *, delivery_missed=True):
            count = delivery_misses.missed(frames-1) if delivery_missed else delivery_misses.count
            save({'event':'prefix_expired_replan','slot':slot,'reason':reason,
                  'phase':phase,
                  'consecutive_without_delivery':count,
                  'delivery_cycle_missed':delivery_missed,
                  'motor_commands_sent':False})
            if count >= 5:
                raise RuntimeError('Repeated plan expiry without delivery; timing cannot sustain control')
            watch.pulse()
        def recover_expired_prefix(observation, *, delivery_missed=True):
            slot=prefix.index
            reason=prefix.discard_if_expired([observation],time.monotonic())
            if reason is None:return False
            record_expired_prefix(slot,reason,'before_delivery',delivery_missed=delivery_missed)
            return True
        def poll_candidate_state():
            watch.check()
            if not candidate_trial:return
            if policy.state_history and time.monotonic()-policy.state_history[-1][0]<.04:return
            with watch.lock:
                watch.check()
                extra_q=read_pose(buses,armed)
                stamp=time.monotonic()
            policy.observe_state(stamp,extra_q)
            save({'event':'independent_state_observation','host_sample_monotonic':stamp,'native_state':extra_q.tolist()})
        while True:
            watch.check()
            cycle_log.flush()
            if armed and time.monotonic()-armed_at >= args.seconds: break
            if candidate_trial and not direct_mode and commands >= 6: break
            if candidate_trial:
                target=start+sample*.094
                if direct_mode:target=schedule.prepare_at(prefix,target)
                while time.monotonic()<target:
                    poll_candidate_state()
                    time.sleep(min(.004,max(0,target-time.monotonic())))
                poll_candidate_state()
            else:wait_for_sample(start, sample)
            sample += 1
            if candidate_trial:
                # Use the inter-command interval to encode already received
                # history, BEFORE acquiring the next time-critical state/view.
                # Cache keys retain immutable sequence IDs and receipt times.
                prefetch_packets=[]
                for role,camera in cameras.items():
                    retained=camera.history_since(camera_history_sequences[role],
                        not_before=camera_history_after,not_after=time.monotonic())
                    if retained:
                        receipts=policy.observe_camera_frames(role,retained)
                        camera_history_sequences[role]=retained[-1].sequence
                        prefetch_packets.extend((role,p) for p in list(policy.camera_history[role])[-min(len(retained),4):])
                        save({'event':'independent_camera_receipts','role':role,'receipts':receipts,
                              'phase':'before_capture_prefetch'})
                if prefetch_packets:
                    save({'event':'history_feature_prefetch',**policy.engine.prepare_packets(prefetch_packets)})
            with watch.lock:
                watch.check()
                check_servo_health(buses,armed,JOINTS[(sample-1)%5])
                # Same thermal checks, before acquiring a time-critical input.
                thermal = temperatures(buses)
                if any(not 0 <= float(t) < 55 for values in thermal.values() for t in values.values()):
                    raise RuntimeError('Runtime thermal cutoff')
            save({'event':'temperatures','phase':'before_capture','values':thermal})
            if candidate_trial and direct_mode:
                capture_due=schedule.capture_at(prefix)
                while time.monotonic()<capture_due:
                    watch.check();recorder.check()
                    if armed and time.monotonic()-armed_at>=args.seconds:
                        raise RuntimeError('Trial deadline reached before fresh capture')
                    poll_candidate_state()
                    time.sleep(min(.002,max(0.,capture_due-time.monotonic())))
                save({'event':'fresh_capture_schedule','capture_due':capture_due,
                      'capture_started':time.monotonic(),'capture_lead_s':schedule.capture_lead})
            cycle_log.begin_cycle()
            if candidate_trial:
                def admission_stop_check():
                    watch.check()
                    if armed and time.monotonic()-armed_at >= args.seconds:
                        raise RuntimeError('Trial deadline reached while awaiting new input')
                    poll_candidate_state()
                if not armed and not watch.enable_attempted and not prearm_history.complete:
                    captures,admission=wait_for_prearm_camera_pair(
                        cameras,last_sequence,admission_stop_check,
                        deadline=prearm_history.started+prearm_history.timeout,
                        armed=armed,torque_enable_attempted=watch.enable_attempted)
                else:
                    captures,admission=wait_for_new_camera_pair(cameras,last_sequence,admission_stop_check)
                save({'event':'camera_admission',**admission})
            else:
                captures = {r:c.snapshot() for r,c in cameras.items()}
            now = time.monotonic()
            for role, image in captures.items():
                if image.sequence <= last_sequence[role] or not 0 <= now-image.captured_monotonic <= .15:
                    raise RuntimeError('Stale or repeated camera frame')
                last_sequence[role] = image.sequence
            with watch.lock:
                watch.check()
                read_timing = {}
                q = read_pose(buses, armed, timing_out=read_timing)
            anchor = time.monotonic()
            if candidate_trial:
                retained_by_role = {}
                for role,camera in cameras.items():
                    retained=camera.history_since(camera_history_sequences[role],
                        not_before=camera_history_after,not_after=anchor)
                    retained_by_role[role] = retained
                    if retained:
                        receipts=policy.observe_camera_frames(role,retained)
                        camera_history_sequences[role]=retained[-1].sequence
                        save({'event':'independent_camera_receipts','role':role,'receipts':receipts})
                captures = refresh_captures_at_anchor(captures,retained_by_role,anchor)
                last_sequence = {r:f.sequence for r,f in captures.items()}
            obs = {'host_sample_monotonic':anchor, 'native_state':q.tolist(),
                   'camera':{r:{'sequence':f.sequence,'received_monotonic':f.captured_monotonic} for r,f in captures.items()}}
            history.append(obs)
            for role, image in captures.items():
                view_history[role].append(cv2.cvtColor(image.frame, cv2.COLOR_BGR2RGB))
            recorder.submit(frames,{role:image.frame for role,image in captures.items()})
            save({'event':'observation','frame':frames, 'state_read_timing':read_timing, **obs}); frames += 1
            if candidate_trial:
                if len(history) < 6:
                    prep=policy.prepare_observation(obs,{r:v[-1] for r,v in view_history.items()})
                else:
                    # Encode all missing SELECTED packets in one model batch,
                    # not an eager current pair followed by a second batch.
                    policy.observe_state(obs['host_sample_monotonic'],q)
                    prep={'encoded_packets':0,'mode':'deferred_to_selected_packet_batch'}
                save({'event':'incremental_encoding','frame':frames-1,**prep})
                if not armed and not prearm_history.complete and time.monotonic()-prearm_history.started >= prearm_history.timeout:
                    raise RuntimeError('Startup history did not become valid within 3 seconds; no torque enabled')
                if not armed and not prearm_history.complete and len(history) >= 6:
                    readiness = prearm_history.check(
                        policy.history_buffer(list(history),{r:list(v) for r,v in view_history.items()}),
                        time.monotonic(),armed=armed)
                    save({'event':'prearm_history_readiness','frame':frames-1,**readiness})
                    if not readiness['ready']:
                        if readiness['waits'] == 1:
                            print('STARTUP: collecting valid causal history with torque OFF (maximum 3 seconds)',flush=True)
                        watch.pulse(); continue
            if len(history) < (6 if candidate_trial else 5):
                watch.pulse(); continue
            inference_started = time.monotonic()
            reuse_prefix=args.exec_steps > 1 and prefix.active
            if reuse_prefix:
                # A cached step is not trusted solely because cameras are fresh.
                # Recompute the policy on those images; source clocks stay real.
                action, reply, action_observations = policy.predict_observations(list(history),
                    {r:list(v) for r,v in view_history.items()})
                timing = reply['alignment']
            elif candidate_trial:
                action, reply, action_observations = policy.predict_observations(list(history),
                    {r:list(v) for r,v in view_history.items()})
                timing = reply['alignment']
            else:
                timing = validate_live_history(list(history), time.monotonic())
                action, reply = policy.predict([list(view_history['global']),list(view_history['wrist'])],
                                              [o['native_state'] for o in history], mode='live_control_proposal')
                action_observations = list(history)
            inference_completed = time.monotonic()
            fresh_action = action
            save({'event':'prediction', 'checking_cached_prefix':reuse_prefix, 'frame':frames-1, 'response':reply, 'timing':timing,
                  'inference_started_monotonic':inference_started,
                  'inference_completed_monotonic':inference_completed})
            if reply['domain_correction_max_native'] != 0:
                raise RuntimeError('Initial execution qualification requires raw output without domain correction')
            # Prepare/infer BEFORE the due time. Only delivery waits for its
            # slot. Waiting is outside the serial lock so the watchdog can stop.
            if direct_mode:
                delivery_due=schedule.due(prefix)
                save({'event':'pipeline_schedule','frame':frames-1,
                      'delivery_due':delivery_due,'inference_completed':inference_completed,
                      'preparation_lead_s':schedule.preparation_lead,
                      'capture_lead_s':schedule.capture_lead})
                while time.monotonic()<delivery_due:
                    watch.check();recorder.check()
                    if armed and time.monotonic()-armed_at>=args.seconds:
                        raise RuntimeError('Trial deadline reached before delivery slot')
                    time.sleep(min(.002,max(0.,delivery_due-time.monotonic())))
            with watch.lock:
                watch.check()
                measured_timing = {}
                measured = read_pose(buses, armed, timing_out=measured_timing)
                if reuse_prefix:
                    # A dangerous fresh prediction must stop, not be masked by
                    # continuing an older plan. This check has no clutch effects.
                    guard.check_body_proposal(action, measured)
                    if recover_expired_prefix(obs,delivery_missed=False):
                        reuse_prefix=False
                    else:
                        action,reuse_prefix,review=review_cached_prefix(
                            prefix,action,timing['action_anchor'],measured,guard,
                            action_observations,time.monotonic)
                        save({'event':'prefix_consistency_review','frame':frames-1,**review})
                if reuse_prefix:
                    # A valid cached slot can still lack the full pair-write
                    # reserve. Replan from the ALREADY computed fresh output
                    # before mutating contact state, not after wasting a tick.
                    budget=review_prefix_delivery_budget(prefix,action_observations,[obs],
                        time.monotonic(),reserve=PAIR_RESERVE_S,
                        trial_deadline=armed_at+args.seconds if armed else float('inf'))
                    save({'event':'prefix_delivery_budget','frame':frames-1,**budget})
                    if budget['replace_with_fresh']:
                        guard.check_body_proposal(fresh_action,measured)
                        prefix.clear()
                        action=fresh_action
                        reuse_prefix=False
                        save({'event':'prefix_budget_replan','frame':frames-1,
                              'reason':'old_cache_lacks_pair_reserve_fresh_proposal_has_reserve',
                              'source_timestamps_unchanged':True,'motor_commands_sent':False})
                if args.exec_steps > 1:
                    if not reuse_prefix:
                        prefix.load(action,action_observations,time.monotonic(),anchor=timing['action_anchor'])
                    save({'event':'prefix_selection','frame':frames-1,'slot':prefix.index,
                          'exec_steps':args.exec_steps,'verified_cached_prefix':reuse_prefix,
                          'body_source':'cached_prefix' if reuse_prefix else 'fresh_prediction',
                          'gripper_source':'fresh_prediction_then_contact_guard',
                          'gripper_action_anchor':timing['action_anchor'],
                          'source_observations':prefix.source,'action_anchor':prefix.anchor,
                          'selected_action':action[0].tolist(),'planned_due':prefix.next_due})
                sent, contact = guard.propose(action, measured, action_observations, time.monotonic())
                save({'event':'action_comparison', 'frame':frames-1,
                      'selected_chunk_policy':'cached_body_fresh_grippers' if reuse_prefix else 'fresh_model_chunk',
                      'pre_command_read_timing':measured_timing,
                      **action_comparison(action,sent,measured,guard.last)})
                if candidate_trial:
                    save({'event':'tracking_governor','frame':frames-1,**guard.tracking_status})
                if not armed:
                    # Read-only/pre-arm qualification includes the SAME pair
                    # reserve as execution; a fresh prediction alone is not a
                    # passing transport-budget test. No motor calls here.
                    dry_deadline=min(observation_deadline(action_observations),observation_deadline([obs]))
                    if args.exec_steps>1:
                        dry_deadline=min(dry_deadline,
                            observation_deadline(prefix.source,.15+prefix.index*prefix.period),prefix.next_due+.15)
                    dry_remaining=dry_deadline-time.monotonic()
                    save({'event':'readonly_delivery_budget','frame':frames-1,
                          'remaining_seconds':dry_remaining,'required_seconds':PAIR_RESERVE_S,
                          'passed':dry_remaining>=PAIR_RESERVE_S,'motor_commands_sent':False})
                    if dry_remaining < PAIR_RESERVE_S:
                        slot=prefix.index
                        prefix.clear()
                        record_expired_prefix(slot,'Insufficient read-only bimanual delivery headroom','readonly')
                        continue
                    if not args.execute:
                        dry_cycles+=1
                        delivery_misses.delivered()
                        slot=prefix.index if args.exec_steps>1 else 0
                        dry_slots[slot]=dry_slots.get(slot,0)+1
                        save({'event':'dry_run_passed', 'would_send':sent.tolist(), 'motor_commands_sent':False,
                              'cycle':dry_cycles,'slot':slot,
                              'delivery_freshness':validate_action_freshness(action_observations,time.monotonic())})
                        if direct_mode:
                            # Shadow command history only; measured joints are
                            # never replaced by predicted/simulated positions.
                            guard.commit(sent)
                            schedule.delivered(time.monotonic())
                        if args.exec_steps > 1:prefix.commit()
                        if dry_cycles>=args.dry_cycles:
                            missing=[i for i in range(args.exec_steps) if not dry_slots.get(i,0)]
                            if missing:
                                raise RuntimeError(f'Read-only qualification missed action slots {missing}; requested prefix NOT established')
                            break
                        watch.pulse();continue
                    # Fresh camera/model check occurred while every servo was still disabled.
                    if candidate_trial and np.max(np.abs(measured-initial)) > 1.5:
                        raise RuntimeError('Initial pose shifted before arming')
                    arm_seeded(buses, measured, int(config['follower_gripper_torque_limit']), watch)
                    armed = True; armed_at = time.monotonic()
                    # Preserve the original reference: arming displacement also
                    # counts against the supervised trial's total envelope.
                    guard = guard_type(initial if candidate_trial else measured, config['autonomous_gripper'])
                    if candidate_trial:
                        post_arm = read_pose(buses, armed=True)
                        if np.max(np.abs(post_arm-initial)) > 1.5:
                            raise RuntimeError('Measured arming motion exceeded supervised envelope')
                    save({'event':'armed_seeded_pose_only','pose':measured.tolist()})
                    print('ARMED: collecting fresh post-enable history, ESC stops', flush=True)
                    history.clear()
                    prefix.clear()
                    schedule.reset()
                    camera_history_after=time.monotonic()
                    if candidate_trial:
                        for stream in policy.camera_history.values():stream.clear()
                    for h in view_history.values(): h.clear()
                    if candidate_trial:policy.state_history.clear()
                    start = time.monotonic()+.094; sample = 0
                    watch.pulse(); continue
                # Check both-arm admission before either bus is written. If
                # the plan alone expired, drop it and acquire/replan next loop.
                # Live-sensor expiry still raises and verified shutdown runs.
                if args.exec_steps > 1 and recover_expired_prefix(obs):
                    continue
                if candidate_trial and np.max(np.abs(sent-guard.last))<=1e-9:
                    # Servos retain their existing target. No duplicate goal
                    # packet or rearming. A sequential prefix still advances
                    # its time slot; default first-only mode keeps replanning.
                    save({'event':'goal_held_without_write','frame':frames-1,
                          'pose':measured.tolist(),'goal':guard.last.tolist()})
                    final_pose=measured.tolist()
                    if direct_mode:schedule.delivered(time.monotonic())
                    if args.exec_steps > 1:prefix.commit()
                    watch.pulse();continue
                if args.exec_steps > 1 and recover_expired_prefix(obs):
                    continue
                deadline=min(observation_deadline(action_observations),observation_deadline([obs]),
                             armed_at+args.seconds)
                if args.exec_steps>1:
                    deadline=min(deadline,observation_deadline(prefix.source,.15+prefix.index*prefix.period),
                                 prefix.next_due+.15)
                def delivery_check():
                    watch.check()
                    recorder.check()
                    validate_action_freshness(action_observations, time.monotonic())
                delivery_events=[]
                try:
                    delivered=dispatch_pair(buses,{s:dict(zip(JOINTS,v)) for s,v in zip(SIDES,sent.reshape(2,6))},
                        deadline=deadline,check=delivery_check,events=delivery_events,frame=frames-1,contact=contact)
                except BaseException:
                    # Defer disk I/O until AFTER verified shutdown on failure.
                    pending_delivery_events.extend(delivery_events)
                    raise
                for event in delivery_events:save(event)
                if not delivered:
                    slot=prefix.index
                    prefix.clear()
                    record_expired_prefix(slot,'Insufficient bimanual delivery headroom','before_first_write')
                    continue
                guard.commit(sent); commands += 1
                executed_slot=prefix.index if args.exec_steps>1 else 0
                command_slots[executed_slot]=command_slots.get(executed_slot,0)+1
                if direct_mode:schedule.delivered(time.monotonic())
                delivery_misses.delivered()
                if args.exec_steps > 1:prefix.commit()
            with watch.lock:
                watch.check()
                after = read_pose(buses, armed=True)
                if candidate_trial and not direct_mode and np.max(np.abs(after-initial)) > 1.5:
                    raise RuntimeError('Post-command measured excursion exceeded 1.5 units')
                save({'event':'post_command_state','pose':after.tolist(),
                      'max_initial_displacement':float(np.max(np.abs(after-initial)))})
            watch.pulse()
            final_pose = after.tolist()
            if commands % 5 == 0:
                print(json.dumps({'commands':commands,'elapsed_s':time.monotonic()-armed_at,
                    'last_action_slot':executed_slot,'delivered_slots':command_slots,
                    'max_measured_displacement':float(np.max(np.abs(measured-initial)))}), flush=True)
    except BaseException as exc:
        failure = f'{type(exc).__name__}: {exc}'
        print('TRIAL STOP: '+failure, flush=True)
    finally:
        # Stop motors BEFORE waiting for cameras/video finalization.
        if watch:
            try: watch.finish()
            except Exception as exc: shutdown['watchdog_error'] = str(exc)
        try:
            shutdown['followers'] = close_followers(buses, torque_enable_attempted=bool(watch and watch.enable_attempted))
        except Exception as exc:
            shutdown['followers'] = getattr(exc, 'report', {})
            shutdown['stop_error'] = str(exc)
            print('STOP VERIFICATION FAILED: USE PHYSICAL POWER STOP', flush=True)
        if shutdown.get('stop_error') or shutdown.get('watchdog_error') or (watch and watch.report and watch.report.get('physical_stop_required')):
            try:latch_stop_failure(shutdown)
            except Exception as exc:
                shutdown['interlock_write_error']=str(exc)
                print('FAILED TO PERSIST MOTION BLOCK: DO NOT RESTART',flush=True)
        for event in pending_delivery_events:save(event)
        try:cycle_log.flush()
        except Exception as exc:shutdown['logging_error']=str(exc)
        for camera in cameras.values(): camera.stop()
        if recorder:
            try: shutdown['recording'] = recorder.close()
            except Exception as exc: shutdown['recording_error'] = str(exc)
        if policy: policy.close()
        log.close()
        report = {'checkpoint':str(args.checkpoint), 'execute_requested':args.execute,
            'execution_revision':'measured_direction_fresh_budget_v2',
            'control_mode':args.control_mode,'execution_profile':str(args.execution_profile),
            'exec_steps':args.exec_steps,
            'prefix_policy':'measured-position body direction; fresh-budget fallback; fresh grippers then contact guard; exec_steps is maximum' if args.exec_steps>1 else 'fresh-first-only',
            'torque_enable_attempted':bool(watch and watch.enable_attempted),
            'model_command_cycles':commands,'observation_frames':frames,'failure':failure,
            'model_command_slots':command_slots,
            'dry_run_passed_cycles':dry_cycles,
            'dry_run_admitted_slots':dry_slots,
            'schedule_policy':'early history preparation; phase-aligned fresh capture; no catch-up bursts; unchanged input deadlines',
            'last_measured_pose':final_pose,'shutdown':shutdown,
            'watchdog':watch.report if watch else None,
            'task_success':'NOT ESTABLISHED: initial closed-loop qualification only',
            'video_timing':'constant nominal 94ms sample period; exact host timestamps in control.jsonl'}
        (args.output/'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    if failure or shutdown.get('stop_error') or shutdown.get('watchdog_error') or shutdown.get('recording_error') or shutdown.get('logging_error'):
        raise SystemExit(1)


if __name__ == '__main__':
    with DeferredInterruptStop() as interrupts:
        main(interrupts=interrupts)
