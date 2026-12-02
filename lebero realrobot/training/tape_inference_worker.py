"""SSH-stdio prediction worker. No listening socket, serial access, or motor commands."""
import argparse
import json
import sys
import time
from pathlib import Path
import torch
import cv2
from infer_tape_wam import TapeInPolicy
from tape_rpc_protocol import unpack_views,MAX_LINE


def emit(payload):
    print(json.dumps(payload,allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    policy=TapeInPolicy(args.checkpoint)
    warmup_seconds=policy.warmup()
    emit({'ready':True,'schema':'litec-tape-predict-xor-v2','checkpoint':str(args.checkpoint),'checkpoint_step':policy.saved['step'],
          'task_id':1,'robot_commands_sent':False,'warmed_up':True,'warmup_seconds':warmup_seconds,
          'warmup_scope':'neutral tensor kernel initialization only; not a task readiness test'})
    while True:
        line=sys.stdin.buffer.readline(MAX_LINE+1)
        if not line: break
        if len(line)>MAX_LINE or not line.endswith(b'\n'):
            emit({'ok':False,'error':'Oversized or incomplete protocol line','request_id':None})
            break
        identifier=None
        try:
            req=json.loads(line)
            identifier=req['request_id']
            if not isinstance(identifier,str) or len(identifier)>80:
                raise ValueError('Invalid request ID')
            if req.get('schema')!='litec-tape-predict-xor-v2' or req.get('task_id')!=1:
                raise ValueError('Wrong inference contract')
            if req.get('mode') not in ('recorded_shadow','live_shadow'):
                raise ValueError('Only shadow inference enabled; not an execution service')
            views=unpack_views(req['views'])
            start=time.perf_counter()
            result=policy.predict(*views,req['native_states'])
            emit({'ok':True,'request_id':identifier,'actions':result['actions'].tolist(),
                  'server_inference_seconds':time.perf_counter()-start,
                  'domain_correction_max_native':result['domain_correction_max_native'],
                  'future_latent_shape':list(result['future_latent'].shape),
                  'robot_commands_sent':False,'mode':req['mode']})
        except Exception as exc:
            emit({'ok':False,'request_id':identifier,'error':f'{type(exc).__name__}: {exc}',
                  'robot_commands_sent':False})


if __name__=='__main__': main()
