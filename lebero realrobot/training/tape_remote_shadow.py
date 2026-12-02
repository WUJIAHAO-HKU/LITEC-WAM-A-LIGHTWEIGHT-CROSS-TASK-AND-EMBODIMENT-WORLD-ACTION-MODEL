"""Local recorded-observation -> SSH server -> predicted actions. NEVER controls hardware."""
import argparse
import json
import os
import queue
import shlex
import subprocess
import threading
import time
import uuid
from pathlib import Path
import cv2
import numpy as np
from tape_rpc_protocol import pack_views,validate_reply,MAX_LINE

REMOTE_ROOT='/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot/training'
REMOTE_PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
CHECKPOINT=REMOTE_ROOT+'/tape_in_three_episodes_20260919_v1/full_fit_refined/best.pt'
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


class RecordedRemotePolicy:
    def __init__(self,host='A100',checkpoint=CHECKPOINT):
        if not isinstance(checkpoint,str) or not checkpoint.startswith(REMOTE_ROOT+'/') or not checkpoint.endswith('.pt') or '..' in checkpoint.split('/'):
            raise ValueError('Checkpoint must be an explicit model file in the remote training workspace')
        self.checkpoint=checkpoint
        command=' '.join(shlex.quote(x) for x in (REMOTE_PY,REMOTE_ROOT+'/tape_inference_worker.py','--checkpoint',checkpoint))
        self.process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=10',host,command],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        self.replies=queue.Queue()
        def read():
            while True:
                line=self.process.stdout.readline(MAX_LINE+1)
                if not line:
                    self.replies.put(RuntimeError('SSH worker closed'));break
                try:
                    if len(line)>MAX_LINE: raise ValueError('Oversized worker response')
                    self.replies.put(json.loads(line))
                except Exception as exc:
                    self.replies.put(exc);break
        self.reader=threading.Thread(target=read,daemon=True)
        self.reader.start()
        try:
            self.ready=self.receive(40.)
            if (self.ready.get('ready') is not True or self.ready.get('checkpoint')!=self.checkpoint
                    or self.ready.get('schema')!='litec-tape-predict-xor-v2'
                    or self.ready.get('warmed_up') is not True):
                raise ValueError('Unexpected worker/checkpoint')
        except Exception:
            self.close();raise

    def receive(self,timeout):
        try: result=self.replies.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError('Worker timeout; connection discarded, no stale reply can be reused')
        if isinstance(result,Exception): raise result
        return result

    def predict(self,views,states,*,mode='recorded_shadow'):
        if mode not in ('recorded_shadow','live_shadow'):
            raise ValueError('Prediction only; execution modes are not supported')
        started=time.perf_counter()
        identifier=str(uuid.uuid4())
        payload={'schema':'litec-tape-predict-xor-v2','mode':mode,'task_id':1,
                 'request_id':identifier,'views':pack_views(*views),'native_states':states}
        wire=(json.dumps(payload,allow_nan=False)+'\n').encode('utf-8')
        if len(wire)>MAX_LINE: raise ValueError('Request exceeds protocol limit')
        self.process.stdin.write(wire);self.process.stdin.flush()
        reply=self.receive(10.)
        actions=validate_reply(reply,identifier)
        reply.update(roundtrip_seconds=time.perf_counter()-started,request_bytes=len(wire))
        return actions,reply

    def close(self):
        if self.process.poll() is None:
            try: self.process.stdin.close()
            except OSError: pass
            try: self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try: self.process.wait(timeout=3)
                except subprocess.TimeoutExpired: self.process.kill();self.process.wait()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('tape_in_manifest.json'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples',type=int,default=20)
    args=p.parse_args()
    if args.samples<5: p.error('At least five samples required')
    if args.output.exists(): raise FileExistsError(args.output)
    spec=json.loads(args.manifest.read_text(encoding='utf-8'))
    info=[ep for ep in spec['episodes'] if ep['recording']==args.recording.name]
    if len(info)!=1: raise ValueError('No content-verified recording mapping')
    info=info[0]
    if info['physical_views']!=['global','wrist']: raise ValueError('Wrong camera order')
    meta=json.loads((args.recording/'metadata.json').read_text(encoding='utf-8'))
    if [meta['camera_mapping'][role] for role in info['views']]!=info['expected_indices']:
        raise ValueError('Camera mapping mismatch')
    rows=[json.loads(x) for x in (args.recording/'trajectory.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    frames=np.linspace(4,len(rows)-9,args.samples,dtype=int)
    results=[]
    policy=RecordedRemotePolicy()
    try:
        for frame in frames:
            history=rows[frame-4:frame+1]
            streams=[]
            for role in info['views']:
                images=[]
                for row in history:
                    raw=cv2.imdecode(np.fromfile(args.recording/row['images'][role],dtype=np.uint8),cv2.IMREAD_COLOR)
                    if raw is None: raise ValueError('Unreadable image')
                    images.append(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB))
                streams.append(images)
            states=[[row['follower_actual'][side][joint] for side in ('left','right') for joint in JOINTS] for row in history]
            actions,reply=policy.predict(streams,states)
            reply['frame']=int(frame)
            results.append(reply)
            print(json.dumps({k:reply[k] for k in ('frame','roundtrip_seconds','server_inference_seconds','request_bytes')}),flush=True)
    finally:
        policy.close()
    times=[x['roundtrip_seconds'] for x in results[3:]]
    report={'scope':'Recorded-image SSH shadow inference. NOT live camera, not closed-loop execution.',
            'recording':args.recording.name,'checkpoint':policy.ready['checkpoint'],
            'robot_commands_sent':False,'results':results,'warmup_requests_excluded':3,
            'roundtrip_p50_ms':float(np.percentile(times,50)*1000),
            'roundtrip_p95_ms':float(np.percentile(times,95)*1000),
            'roundtrip_max_ms':float(max(times)*1000),
            'note':'One-way image/state age and motor I/O are not included; this is not a control deadline guarantee.',
            'training_period_ms':float(np.median(np.diff([row['t'] for row in rows]))*1000)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as out: json.dump(report,out,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='results'}))


if __name__=='__main__': main()
