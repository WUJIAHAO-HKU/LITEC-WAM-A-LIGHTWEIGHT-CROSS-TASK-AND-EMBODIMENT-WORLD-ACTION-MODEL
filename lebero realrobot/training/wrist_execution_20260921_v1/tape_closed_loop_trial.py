"""Supervised initial model closed-loop qualification; NOT trajectory replay.

Default is dry/read-only. --execute enables a maximum eight-second, six-native-
unit excursion qualification. ESC or a STOP file requests stop. Physical power
stop remains necessary if the USB driver, servo firmware or host fails.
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
from tape_observation_timing import wait_for_sample, validate_live_history, validate_action_freshness
from tape_verified_stop import SIDES, JOINTS, close_followers
from task_thermal_preflight import check_start_temperatures
from tape_camera_binding import load_camera_binding, verify_camera_binding, check_camera_warmup
from action_execution_trace import action_comparison, write_timing
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig


def read_pose(buses, armed=False, timing_out=None):
    q = []
    for side in SIDES:
        bus = buses[side]
        raw = bus.sync_read('Present_Position', normalize=False, num_retry=0)
        for joint in JOINTS:
            cal = bus.calibration[joint]
            if not cal.range_min <= raw[joint] <= cal.range_max:
                raise RuntimeError(f'{side}/{joint}: raw feedback outside calibrated range')
        torque = bus.sync_read('Torque_Enable', normalize=False, num_retry=0)
        if any(torque[j] not in (0,1) or (armed is not None and torque[j] != int(armed)) for j in JOINTS):
            raise RuntimeError(f'{side}: unexpected torque state {torque}')
        read_started = time.monotonic()
        native = bus.sync_read('Present_Position', num_retry=0)
        read_completed = time.monotonic()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--seconds', type=float, default=5.)
    args = parser.parse_args()
    if not 0 < args.seconds <= 8.:
        parser.error('Initial qualification must be at most eight seconds')
    args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path('config.json').read_text())
    camera_binding = load_camera_binding()
    (args.output/'camera_binding.json').write_text(json.dumps(camera_binding, indent=2))
    buses = {}; cameras = {}; watch = None; policy = None
    frames = 0; commands = 0; armed = False; failure = None
    recorder = None; shutdown = {}; final_pose = None
    log = (args.output/'control.jsonl').open('x', buffering=1)
    def save(record):
        log.write(json.dumps({'logged_monotonic':time.monotonic(), **record}, allow_nan=False)+'\n')
    def escape():
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x1B) & 0x8000) or (args.output/'STOP').exists()
    try:
        policy = LocalTapePolicy(args.checkpoint, threads=6)
        (args.output/'model_ready.json').write_text(json.dumps(policy.ready, indent=2))
        for side in SIDES:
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
        guard = ProposalGuard(initial, config['autonomous_gripper'])
        watch = StopWatchdog(buses, key_pressed=escape)
        watch.thread.start()
        recorder = DualRecorder(args.output)
        for role, spec in camera_binding.items():
            camera = CameraWorker(spec['index'], 640, 480, 15, backend=cv2.CAP_DSHOW,reconnect=False)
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
        history = deque(maxlen=5); view_history = {r:deque(maxlen=5) for r in cameras}
        last_sequence = {r:-1 for r in cameras}
        start = time.monotonic(); sample = 0; armed_at = None
        while True:
            watch.check()
            if armed and time.monotonic()-armed_at >= args.seconds: break
            wait_for_sample(start, sample); sample += 1
            with watch.lock:
                watch.check()
                check_servo_health(buses,armed,JOINTS[(sample-1)%5])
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
            obs = {'host_sample_monotonic':time.monotonic(), 'native_state':q.tolist(),
                   'camera':{r:{'sequence':f.sequence,'received_monotonic':f.captured_monotonic} for r,f in captures.items()}}
            history.append(obs)
            for role, image in captures.items():
                view_history[role].append(cv2.cvtColor(image.frame, cv2.COLOR_BGR2RGB))
            recorder.submit(frames,{role:image.frame for role,image in captures.items()})
            save({'event':'observation','frame':frames, 'state_read_timing':read_timing, **obs}); frames += 1
            if len(history) < 5:
                watch.pulse(); continue
            timing = validate_live_history(list(history), time.monotonic())
            inference_started = time.monotonic()
            action, reply = policy.predict([list(view_history['global']),list(view_history['wrist'])],
                                          [o['native_state'] for o in history], mode='live_control_proposal')
            inference_completed = time.monotonic()
            save({'event':'prediction', 'frame':frames-1, 'response':reply, 'timing':timing,
                  'inference_started_monotonic':inference_started,
                  'inference_completed_monotonic':inference_completed})
            if reply['domain_correction_max_native'] != 0:
                raise RuntimeError('Initial execution qualification requires raw output without domain correction')
            with watch.lock:
                watch.check()
                measured_timing = {}
                measured = read_pose(buses, armed, timing_out=measured_timing)
                sent, contact = guard.propose(action, measured, list(history), time.monotonic())
                save({'event':'action_comparison', 'frame':frames-1,
                      'pre_command_read_timing':measured_timing,
                      **action_comparison(action,sent,measured,guard.last)})
                if not armed:
                    if not args.execute:
                        save({'event':'dry_run_passed', 'would_send':sent.tolist(), 'motor_commands_sent':False})
                        break
                    # Fresh camera/model check occurred while every servo was still disabled.
                    arm_seeded(buses, measured, int(config['follower_gripper_torque_limit']), watch)
                    armed = True; armed_at = time.monotonic()
                    guard = ProposalGuard(measured, config['autonomous_gripper'])
                    save({'event':'armed_seeded_pose_only','pose':measured.tolist()})
                    print('ARMED: collecting fresh post-enable history, ESC stops', flush=True)
                    history.clear()
                    for h in view_history.values(): h.clear()
                    start = time.monotonic()+.094; sample = 0
                    watch.pulse(); continue
                if commands % 10 == 0:
                    thermal = temperatures(buses)
                    if any(not 0 <= float(t) < 55 for values in thermal.values() for t in values.values()):
                        raise RuntimeError('Runtime thermal cutoff')
                for side, values in zip(SIDES, sent.reshape(2,6)):
                    watch.check()
                    recorder.check()
                    validate_action_freshness(list(history), time.monotonic())
                    save({'event':'command_attempt', 'side':side, 'frame':frames-1,
                          'goal':dict(zip(JOINTS,values)), 'contact':contact[side]})
                    write_started = time.monotonic()
                    try:
                        buses[side].sync_write('Goal_Position', dict(zip(JOINTS,values)), num_retry=0)
                    except BaseException as exc:
                        save({'event':'command_write_failed','side':side,'frame':frames-1,
                              'write_started_monotonic':write_started,'failed_monotonic':time.monotonic(),
                              'error':str(exc),'physical_delivery_unknown':True})
                        raise
                    write_completed = time.monotonic()
                    save({'event':'command_transmitted', 'side':side, 'frame':frames-1,
                          **write_timing(write_started,write_completed)})
                guard.commit(sent); commands += 1
            watch.pulse()
            final_pose = measured.tolist()
            if commands % 5 == 0:
                print(json.dumps({'commands':commands,'elapsed_s':time.monotonic()-armed_at,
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
        for camera in cameras.values(): camera.stop()
        if recorder:
            try: shutdown['recording'] = recorder.close()
            except Exception as exc: shutdown['recording_error'] = str(exc)
        if policy: policy.close()
        log.close()
        report = {'checkpoint':str(args.checkpoint), 'execute_requested':args.execute,
            'torque_enable_attempted':bool(watch and watch.enable_attempted),
            'model_command_cycles':commands,'observation_frames':frames,'failure':failure,
            'last_measured_pose':final_pose,'shutdown':shutdown,
            'watchdog':watch.report if watch else None,
            'task_success':'NOT ESTABLISHED: initial closed-loop qualification only',
            'video_timing':'constant nominal 94ms sample period; exact host timestamps in control.jsonl'}
        (args.output/'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    if failure or shutdown.get('stop_error') or shutdown.get('watchdog_error') or shutdown.get('recording_error'):
        raise SystemExit(1)


if __name__ == '__main__': main()
