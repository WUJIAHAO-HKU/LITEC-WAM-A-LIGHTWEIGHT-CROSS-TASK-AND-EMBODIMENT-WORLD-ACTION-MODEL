"""Live cameras + read-only follower positions -> remote model. NO MOTOR WRITES."""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'training'))
from tape_remote_shadow import RecordedRemotePolicy,JOINTS,CHECKPOINT
from bimanual_recording import CameraWorker
from safe_relative_joint import assert_unchanged_ports,check_bus
from tape_observation_timing import wait_for_sample,validate_live_history,validate_action_freshness
from tape_verified_stop import close_followers
from tape_async_recorder import DualRecorder
from tape_camera_binding import load_camera_binding, verify_camera_binding, check_camera_warmup
from lerobot.robots.so101_follower import SO101Follower,SO101FollowerConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=8)
    p.add_argument('--checkpoint',default=CHECKPOINT)
    p.add_argument('--backend',choices=('ssh','local_cpu'),default='ssh')
    p.add_argument('--cpu-threads',type=int,default=2)
    p.add_argument('--capture-only',action='store_true',help='Record fresh observed histories without predictions or motor commands')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path('config.json').read_text())
    camera_binding=load_camera_binding()
    (args.output/'camera_binding.json').write_text(json.dumps(camera_binding,indent=2))
    buses={}; cameras={};policy=None;results=[];recorder=None
    try:
        for side in ('left','right'):
            assert_unchanged_ports(config,side)
            follower=SO101Follower(SO101FollowerConfig(port=config['follower_'+side],id=config['follower_id']+'_'+side,cameras={}))
            buses[side]=follower.bus
            follower.bus.connect()
            check_bus(follower.bus,'follower_'+side,raw_tolerance=0)
        if args.backend=='local_cpu':
            from tape_local_policy import LocalTapePolicy
            policy=LocalTapePolicy(checkpoint=args.checkpoint,threads=args.cpu_threads)
        else:
            policy=RecordedRemotePolicy(checkpoint=args.checkpoint)
        (args.output/'model_ready.json').write_text(json.dumps(policy.ready,indent=2))
        recorder=DualRecorder(args.output,write_video=False)
        for role,spec in camera_binding.items():
            cameras[role]=CameraWorker(spec['index'],640,480,15,backend=cv2.CAP_DSHOW,reconnect=False)
            cameras[role].start()
        start=time.monotonic(); previous={'global':-1,'wrist':-1}
        while True:
            try:
                check_camera_warmup(cameras)
                break
            except RuntimeError:
                if time.monotonic()-start>12: raise
                time.sleep(.05)
        verify_camera_binding(camera_binding)
        frame_id=0
        for sample_id in range(args.samples):
            views={'global':[],'wrist':[]};states=[];observations=[]
            history_start=time.monotonic()
            for history_index in range(5):
                recorder.check()
                wait_for_sample(history_start,history_index)
                deadline=time.monotonic()+.4
                while True:
                    frames={role:camera.snapshot() for role,camera in cameras.items()}
                    now=time.monotonic()
                    if all(f.sequence>previous[role] and 0<=now-f.captured_monotonic<.15 for role,f in frames.items()): break
                    if now>deadline: raise RuntimeError('Stale or repeated camera frame')
                    time.sleep(.01)
                # A new sample block can initially wait for a new camera frame.
                # Anchor to its actual first acquisition, not the earlier request;
                # otherwise the second interval is artificially compressed.
                if history_index==0:
                    history_start=now
                q=[]
                for side,bus in buses.items():
                    values=bus.sync_read('Present_Position')
                    q.extend(float(values[joint]) for joint in JOINTS)
                observations.append({'host_sample_monotonic':time.monotonic(),
                    'camera':{role:{'sequence':f.sequence,'received_monotonic':f.captured_monotonic} for role,f in frames.items()},
                    'native_state':q})
                states.append(q)
                for role,f in frames.items():
                    previous[role]=f.sequence
                    views[role].append(cv2.cvtColor(f.frame,cv2.COLOR_BGR2RGB))
                # Keep lossless evidence off the inference critical path, as in
                # the real controller. Queue overflow/error still fails closed.
                recorder.submit(frame_id,{role:f.frame for role,f in frames.items()})
                frame_id+=1
            # Persist observations even when the model rejects its own outputs.
            with (args.output/'input_samples.jsonl').open('a') as out:
                out.write(json.dumps({'sample':sample_id,'observations':observations,
                    'frames':list(range(frame_id-5,frame_id)), 'motor_writes_sent':False})+'\n')
            if args.capture_only:
                validate_live_history(observations,time.monotonic())
                results.append({'sample':sample_id,'scope':'observations only; no prediction or action labels'})
                print(json.dumps(results[-1]),flush=True)
                continue
            try:
                timing=validate_live_history(observations,time.monotonic())
                actions,reply=policy.predict([views['global'],views['wrist']],states,mode='live_shadow')
            except Exception as exc:
                (args.output/'failure.json').write_text(json.dumps({'sample':sample_id,
                    'error':str(exc),'checkpoint':args.checkpoint,'motor_writes_sent':False},indent=2))
                raise
            recorder.check()
            age=time.monotonic()-observations[-1]['host_sample_monotonic']
            try:
                output_freshness={'passed':True,**validate_action_freshness(observations,time.monotonic())}
            except ValueError as exc:
                output_freshness={'passed':False,'reason':str(exc)}
            delta=actions[0]-np.asarray(states[-1])
            item={'sample':sample_id,'observations':observations,'response':reply,
                  'history_timing':timing,
                  'raw_domain_passed':reply['domain_correction_max_native']==0,
                  'post_inference_freshness':output_freshness,
                  'observation_age_at_reply_s':age,'first_action_minus_current':delta.tolist(),
                  'max_first_action_change':float(np.abs(delta).max()),'motor_writes_sent':False}
            results.append(item)
            with (args.output/'shadow.jsonl').open('a') as out:out.write(json.dumps(item)+'\n')
            print(json.dumps({k:item[k] for k in ('sample','observation_age_at_reply_s','first_action_minus_current','max_first_action_change')}),flush=True)
        report={'live_observation':True,'motor_writes_sent':False,'samples':len(results),'images':frame_id*2,
                'checkpoint':policy.ready['checkpoint'],
                'scope':'Read-only live shadow, NOT executed actions or task success'}
        if not args.capture_only:
            report['raw_domain_zero_samples']=sum(r['raw_domain_passed'] for r in results)
            report['freshness_passed_samples']=sum(r['post_inference_freshness']['passed'] for r in results)
            report['execution_authorized']=False
        report['recording']=recorder.close()
        recorder=None
        (args.output/'summary.json').write_text(json.dumps(report,indent=2))
    finally:
        shutdown={'errors':[],'motor_writes_sent':False}
        if policy:
            try:policy.close()
            except Exception as exc:shutdown['errors'].append('policy: '+str(exc))
        for role,camera in cameras.items():
            try:camera.stop()
            except Exception as exc:shutdown['errors'].append(role+': '+str(exc))
        if recorder:
            try:shutdown['recording']=recorder.close()
            except Exception as exc:shutdown['errors'].append('recording: '+str(exc))
        try:shutdown['followers']=close_followers(buses,torque_enable_attempted=False)
        except Exception as exc:
            shutdown['followers']=getattr(exc,'report',{})
            shutdown['errors'].append('followers: '+str(exc))
        (args.output/'shutdown.json').write_text(json.dumps(shutdown,indent=2))
        if shutdown['errors']:raise RuntimeError('Read-only session cleanup incomplete; inspect shutdown.json')


if __name__=='__main__':main()
