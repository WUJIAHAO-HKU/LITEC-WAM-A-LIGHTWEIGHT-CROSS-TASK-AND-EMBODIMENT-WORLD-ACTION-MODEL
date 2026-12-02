"""Real camera/model/encoder timing check. No goal or torque writes, no homing."""
import json,time,argparse
from pathlib import Path
from collections import deque
import cv2
from bimanual_recording import CameraWorker
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_closed_loop_trial import read_pose
from tape_observation_timing import wait_for_new_camera_pair
from tape_camera_binding import load_camera_binding,check_camera_warmup,verify_camera_binding
from safe_relative_joint import assert_unchanged_ports,check_bus
from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(exist_ok=False)
    policy=CandidateTrialPolicy(Path('probe_output/e2e_tape_20260921/bounded_action_head_NOT_DEPLOYABLE.pt'),Path('training/local_runtime/temporal_multiview_shadow_bundle_v1.pt'),Path('training/local_runtime/tape_full_precision_step1000.pt'))
    cfg=json.loads(Path('config.json').read_text());buses={};cams={};results=[];failure=None
    try:
        for side in ('left','right'):
            assert_unchanged_ports(cfg,side)
            f=SO101Follower(SO101FollowerConfig(port=cfg['follower_'+side],id=cfg['follower_id']+'_'+side,cameras={}))
            buses[side]=f.bus;f.bus.connect();check_bus(f.bus,side)
        read_pose(buses,False)
        binding=load_camera_binding(Path('probe_output/current_camera_identity_20260921_b/verified_binding.json'))
        for r,spec in binding.items():
            cam=CameraWorker(spec['index'],640,480,15,backend=cv2.CAP_DSHOW,reconnect=False,history_size=32);cams[r]=cam;cam.start()
        deadline=time.monotonic()+12
        while True:
            try:check_camera_warmup(cams);break
            except RuntimeError:
                if time.monotonic()>deadline:raise
                time.sleep(.03)
        verify_camera_binding(binding)
        history=deque(maxlen=16);views={r:deque(maxlen=16) for r in cams};seen={r:-1 for r in cams}
        last_control_sequences={r:-1 for r in cams}
        def poll_state():
            if not policy.state_history or time.monotonic()-policy.state_history[-1][0]>=.04:
                q=read_pose(buses,False);policy.observe_state(time.monotonic(),q)
        start=time.monotonic();next_tick=start
        for i in range(50):
            while time.monotonic()<next_tick:
                t=time.monotonic()
                if not policy.state_history or t-policy.state_history[-1][0]>=.04:
                    q=read_pose(buses,False);policy.observe_state(time.monotonic(),q)
                time.sleep(.003)
            frames,_=wait_for_new_camera_pair(cams,last_control_sequences,poll_state)
            last_control_sequences={r:f.sequence for r,f in frames.items()}
            q=read_pose(buses,False);anchor=time.monotonic()
            obs=dict(host_sample_monotonic=anchor,native_state=q.tolist(),camera={r:dict(sequence=f.sequence,received_monotonic=f.captured_monotonic) for r,f in frames.items()})
            history.append(obs)
            for r,cam in cams.items():
                retained=cam.history_since(seen[r],not_before=start,not_after=anchor)
                if retained:policy.observe_camera_frames(r,retained);seen[r]=retained[-1].sequence
                views[r].append(cv2.cvtColor(frames[r].frame,cv2.COLOR_BGR2RGB))
            policy.prepare_observation(obs,{r:v[-1] for r,v in views.items()})
            if len(history)>=6:
                action,reply,_=policy.predict_observations(list(history),{r:list(v) for r,v in views.items()})
                results.append(dict(frame=i,inference_s=reply['inference_seconds'],alignment=reply['alignment'],domain_overshoot=reply['raw_domain_overshoot_native']))
            # Deliberately include 125--156 ms control spacing like the failure.
            next_tick=max(next_tick+.125+(i%3==0)*.031,time.monotonic()+.03)
    except Exception as exc:failure=repr(exc)
    finally:
        for c in cams.values():c.stop()
        for b in buses.values():
            try:b.disconnect(disable_torque=False)
            except Exception as exc:failure=failure or repr(exc)
        policy.close()
        report=dict(robot_commands_sent=False,torque_enable_attempted=False,predictions=len(results),failure=failure,results=results)
        (args.output/'result.json').write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k!='results'}))
    if failure:raise SystemExit(1)

if __name__=='__main__':main()
