"""Read-only asynchronous camera/state capture; NO torque or goal writes.

Joint polling runs on its own clock instead of waiting for both cameras. Saved
repeated frames retain original sequences/timestamps. No policy is executed.
"""
import argparse
import json
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from bimanual_recording import CameraWorker
from safe_relative_joint import assert_unchanged_ports,check_bus
from tape_verified_stop import close_followers
from tape_async_recorder import DualRecorder
from tape_camera_binding import load_camera_binding,verify_camera_binding,check_camera_warmup
from tape_time_alignment import TimestampHistoryBuffer
from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig

JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=4.)
    p.add_argument('--shadow-adapter',type=Path)
    p.add_argument('--shadow-base',type=Path)
    a=p.parse_args()
    if not 1<=a.seconds<=30:raise ValueError('Capture must be 1--30 seconds')
    a.output.mkdir(exist_ok=False,parents=True)
    config=json.loads(Path('config.json').read_text())
    binding=load_camera_binding();verify_camera_binding(binding)
    (a.output/'camera_binding.json').write_text(json.dumps(binding,indent=2))
    buses={};cameras={};recorder=None;buffer=TimestampHistoryBuffer()
    executor=None;pending=None;policy=None;predictions=[];last_proposal_global=-1
    count=0;valid=0;held=0;reasons={};packets={r:[] for r in ('global','wrist')}
    try:
        if a.shadow_adapter:
            import torch
            torch.set_num_threads(4);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
            sys.path.insert(0,str(Path(__file__).parent/'training'))
            from infer_tape_temporal import TimestampedTapeInference
            policy=TimestampedTapeInference(a.shadow_adapter,base_override=a.shadow_base)
            policy.warmup()
            executor=ThreadPoolExecutor(max_workers=1)
        elif a.shadow_base:
            raise ValueError('Base override requires shadow adapter')
        for side in ('left','right'):
            assert_unchanged_ports(config,side)
            robot=SO101Follower(SO101FollowerConfig(port=config['follower_'+side],
                id=config['follower_id']+'_'+side,cameras={}))
            buses[side]=robot.bus;robot.bus.connect()
            check_bus(robot.bus,'follower_'+side,raw_tolerance=0)
        recorder=DualRecorder(a.output,write_video=False)
        for role,spec in binding.items():
            cameras[role]=CameraWorker(spec['index'],640,480,15,backend=cv2.CAP_DSHOW,reconnect=False)
            cameras[role].start()
        start=time.monotonic()
        while True:
            try:check_camera_warmup(cameras);break
            except RuntimeError:
                if time.monotonic()-start>12:raise
                time.sleep(.05)
        verify_camera_binding(binding)
        start=time.monotonic()
        with (a.output/'timestamped_samples.jsonl').open('x') as out:
            while time.monotonic()-start<a.seconds:
                time.sleep(max(0.,start+count*.05-time.monotonic()))
                recorder.check()
                frames={role:cam.snapshot() for role,cam in cameras.items()}
                q=[]
                for side in ('left','right'):
                    position=buses[side].sync_read('Present_Position')
                    q.extend(float(position[j]) for j in JOINTS)
                sampled=time.monotonic()
                for role,f in frames.items():
                    payload=cv2.cvtColor(f.frame,cv2.COLOR_BGR2RGB) if policy else count
                    added=buffer.add_camera(role,int(f.sequence),f.captured_monotonic,payload)
                    if added:packets[role].append(f.captured_monotonic)
                buffer.add_state(sampled,q)
                try:
                    alignment=buffer.aligned(sampled);valid+=1
                    held+=int(any(x[1] or x[4] for x in alignment['timing']))
                except ValueError as exc:
                    reason=str(exc);reasons[reason]=reasons.get(reason,0)+1
                    alignment={'rejected':reason,'execution_authorized':False}
                if pending is not None and pending.done():
                    try:
                        result=pending.result()
                    except ValueError as exc:
                        reason='Inference rejected: '+str(exc)
                        reasons[reason]=reasons.get(reason,0)+1
                        result=None
                    pending=None
                    if result is not None:
                        raw=result.pop('raw_actions');result['raw_actions']=raw.tolist()
                        delivered=time.monotonic()
                        # Delivery delay counts, not just model compute time.
                        age=result['alignment']['oldest_latest_input_age_s']+delivered-result.pop('input_now')
                        result['oldest_input_age_at_delivery_s']=age
                        result['delivery_freshness_passed']=age<=.15
                        predictions.append(result)
                        with (a.output/'temporal_shadow.jsonl').open('a') as log:log.write(json.dumps(result)+'\n')
                # Wait for a new global observation with enough remaining
                # freshness budget; do not waste inference on near-expired input.
                if (policy and pending is None and 'rejected' not in alignment
                    and alignment['oldest_latest_input_age_s']<=.06
                    and frames['global'].sequence>last_proposal_global):
                    snapshot=TimestampHistoryBuffer()
                    snapshot.states=list(buffer.states)
                    snapshot.cameras={r:list(x) for r,x in buffer.cameras.items()}
                    pending=executor.submit(policy.predict_buffer,snapshot)
                    last_proposal_global=frames['global'].sequence
                recorder.submit(count,{role:f.frame for role,f in frames.items()})
                out.write(json.dumps(dict(frame=count,host_sample_monotonic=sampled,
                    native_state=q,camera={r:dict(sequence=int(f.sequence),received_monotonic=f.captured_monotonic)
                                           for r,f in frames.items()},alignment=alignment,
                    motor_writes_sent=False))+'\n')
                count+=1
        recording=recorder.close();recorder=None
        rates={r:((len(ts)-1)/(ts[-1]-ts[0]) if len(ts)>1 else None) for r,ts in packets.items()}
        summary=dict(samples=count,timing_valid_histories=valid,histories_using_explicit_held_frames=held,
            camera_receipt_fps=rates,rejection_reasons=reasons,recording=recording,
            scope='Input timing capture only; not predictions or task success',motor_writes_sent=False)
        if policy:
            summary.update(scope='Live read-only learned proposals; NOT executed actions or task success',
                evaluated_proposals=len(predictions),fresh_at_delivery=sum(r['delivery_freshness_passed'] for r in predictions),
                raw_domain_zero=sum(r['raw_domain_overshoot_native']==0 for r in predictions),
                max_raw_overshoot_native=max((r['raw_domain_overshoot_native'] for r in predictions),default=None))
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
    finally:
        errors=[]
        if executor:
            try:executor.shutdown(wait=True,cancel_futures=True)
            except Exception as exc:errors.append('inference: '+str(exc))
        for r,camera in cameras.items():
            try:camera.stop()
            except Exception as exc:errors.append(r+': '+str(exc))
        if recorder:
            try:recorder.close()
            except Exception as exc:errors.append('recorder: '+str(exc))
        try:closed=close_followers(buses,torque_enable_attempted=False)
        except Exception as exc:closed={};errors.append('followers: '+str(exc))
        (a.output/'shutdown.json').write_text(json.dumps(dict(errors=errors,followers=closed,motor_writes_sent=False),indent=2))
        if errors:raise RuntimeError('Read-only cleanup incomplete: '+str(errors))


if __name__=='__main__':main()
