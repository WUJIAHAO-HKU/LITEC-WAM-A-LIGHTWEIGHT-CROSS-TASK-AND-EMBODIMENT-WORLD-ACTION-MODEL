"""Timestamp-aware camera thinning of existing demos; action labels untouched.

Development rates reuse training episodes: this tests rate robustness, not new
scenes, new demonstrations, or real-world task success.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tape_time_alignment import align_history

PROFILES = {
    'recorded': (None,None,0.,0),
    'train_6_10': (6.,10.,0.,11),
    'train_8_6': (8.,6.,0.,12),
    'train_drop': (10.,8.,.04,13),
    'dev_6p5_9': (6.5,9.,0.,71),
    'dev_9_7p5_drop': (9.,7.5,.04,72),
}


def thin_stream(stream, fps, dropout, rng):
    if fps is None and not dropout:return stream
    selected=[];last_bucket=None
    phase=float(rng.uniform(0,1/fps)) if fps else 0.
    for entry in stream:
        bucket=int(np.floor((entry['time']-phase)*fps)) if fps else entry['sequence']
        if bucket==last_bucket:continue
        last_bucket=bucket
        if rng.random()<dropout:continue
        selected.append(entry)
    return selected


class TemporalData:
    def __init__(self, data, root):
        self.data=data;self.rows=[];self.plans={};self.rejections={}
        for ep in data.episodes:
            rows=[json.loads(x) for x in (Path(root)/ep['recording']/'trajectory.jsonl').read_text().splitlines() if x.strip()]
            if len(rows)!=len(ep['state']):raise ValueError('Recording/cache size mismatch')
            if not np.allclose([r['t'] for r in rows],ep['time'].cpu().numpy(),atol=1e-7,rtol=0):
                raise ValueError('Recording/cache timestamp mismatch')
            self.rows.append(rows)
        for name,(gf,wf,drop,seed) in PROFILES.items():
            plans={};reject={};rng=np.random.default_rng(seed)
            for ei,(ep,rows) in enumerate(zip(data.episodes,self.rows)):
                states=[dict(time=float(r['sampled_monotonic']),payload=i) for i,r in enumerate(rows)]
                cameras={}
                for role,fps in zip(('global','wrist'),(gf,wf)):
                    source_role=ep['mapping'][role];stream=[]
                    for i,r in enumerate(rows):
                        info=r['camera'][source_role]
                        if stream and info['sequence']==stream[-1]['sequence']:continue
                        stream.append(dict(sequence=int(info['sequence']),time=float(info['captured_monotonic']),payload=i))
                    cameras[role]=thin_stream(stream,fps,drop,rng)
                for t in range(data.c-1,len(rows)-data.h):
                    anchor=states[t]['time']
                    # Do NOT use a frame captured earlier but only recorded in a
                    # future row: replay availability is bounded by this anchor.
                    available={r:[x for x in s if x['payload']<=t] for r,s in cameras.items()}
                    try:
                        p=align_history(available,states[:t+1],anchor,anchor)
                        plans[(ei,t)]=dict(
                            camera=[[available[r][i]['payload'] for i in p['camera_indices'][r]] for r in ('global','wrist')],
                            state=p['state_indices'],timing=p['timing'])
                    except ValueError as exc:
                        key=str(exc);reject[key]=reject.get(key,0)+1
            self.plans[name]=plans;self.rejections[name]=reject

    def batch(self,pairs,profile):
        v,s,task,a,f,q,sp=self.data.batch(pairs)
        timing=[]
        for j,(ei,t) in enumerate(pairs):
            p=self.plans[profile][(ei,t)];ep=self.data.episodes[ei]
            for view in range(2):
                ids=p['camera'][view]
                v[j,:,view]=ep['visual'][ids,view]
                sp[j,:,view]=self.data.maps[ei][ids,view].float()
            s[j]=ep['state'][p['state']]
            timing.append(p['timing'])
        # a, f and q are EXACTLY the original anchor's action/future labels.
        return v,s,task,a,f,q,sp,torch.tensor(timing,device=v.device,dtype=v.dtype)
