"""Encode a read-only timestamped capture; no action targets and no robot I/O."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'local_runtime'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from train_multitask import load_policy
from so101_wam import normalize
from tape_time_alignment import TimestampHistoryBuffer


def tensor_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('capture','base','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--photometric',action='store_true')
    p.add_argument('--max-contexts',type=int,default=0)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(4);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    base,_=load_policy(a.base,'cpu');base.eval()
    rows=[json.loads(x) for x in (a.capture/'timestamped_samples.jsonl').read_text().splitlines() if x.strip()]
    if any(r.get('motor_writes_sent') is not False for r in rows):raise ValueError('Not read-only observations')
    buffer=TimestampHistoryBuffer();samples=[];images={};rejected={}
    variants=[(1.,1.,1.,1.)]
    if a.photometric:
        variants += [(g,1.,1.,1.) for g in (.6,.8,1.2,1.5)]
        variants += [(1.,g,1.,1.) for g in (.7,.85,1.15,1.3)]
        variants += [(1.,1.,g,1.) for g in (.8,1.2)]
        variants += [(1.,1.,1.,g) for g in (.8,1.2)]
        variants += [(.8,.85,1.,1.),(1.2,1.15,1.,1.)]
    eligible=[r['frame'] for r in rows if 'rejected' not in r.get('alignment',{})]
    selected=set(eligible if not a.max_contexts else [eligible[i] for i in np.linspace(0,len(eligible)-1,min(a.max_contexts,len(eligible)),dtype=int)])
    for row in rows:
        for role,cam in row['camera'].items():
            key=(role,cam['sequence'])
            if key not in images:
                bgr=cv2.imdecode(np.fromfile(a.capture/role/f"{row['frame']:06d}.png",dtype=np.uint8),cv2.IMREAD_COLOR)
                if bgr is None:raise ValueError('Missing captured frame')
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                im=cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
                view=0 if role=='global' else 1
                pixels=np.stack([np.clip((im**var[view+2])*var[view],0,1) for var in variants])
                x=torch.from_numpy(pixels).permute(0,3,1,2)*2-1
                with torch.no_grad():
                    grid=base.backbone.visual.net(x);mean=grid.mean((-2,-1))
                images[key]=(mean,(grid-mean[:,:,None,None]).half())
            buffer.add_camera(role,cam['sequence'],cam['received_monotonic'],key)
        buffer.add_state(row['host_sample_monotonic'],row['native_state'])
        try:plan=buffer.aligned(row['host_sample_monotonic'])
        except ValueError as exc:
            rejected[str(exc)]=rejected.get(str(exc),0)+1;continue
        if row['frame'] not in selected:continue
        state=torch.tensor([buffer.states[i]['payload'] for i in plan['state_indices']])
        for variant in range(len(variants)):
            features=[];spatial=[]
            for role in ('global','wrist'):
                keys=[buffer.cameras[role][i]['payload'] for i in plan['camera_indices'][role]]
                features.append(torch.stack([images[k][0][variant] for k in keys]))
                spatial.append(torch.stack([images[k][1][variant] for k in keys]))
            samples.append(dict(visual=torch.stack(features,1),spatial=torch.stack(spatial,1),
                                state=normalize(state),timing=torch.tensor(plan['timing']),variant=variant,
                                frame=row['frame'],timestamp=row['host_sample_monotonic']))
    if not samples:raise ValueError('No timing-valid history')
    pack={k:torch.stack([s[k] for s in samples]) for k in ('visual','spatial','state','timing')}
    pack.update(schema='timestamped_unlabelled_shadow_v1',has_action_labels=False,
                backbone_digest=tensor_digest(base.backbone.state_dict()),
                recording=str(a.capture),frames=[s['frame'] for s in samples],
                times=[s['timestamp'] for s in samples],rejections=rejected,
                photometric_variants=variants,variant_ids=[s['variant'] for s in samples],
                scope='Saved observed inputs; NOT live inference, NOT execution or action labels')
    torch.save(pack,a.output)
    print(json.dumps(dict(samples=len(samples),unique_images=len(images),rejected=rejected,output=str(a.output))),flush=True)


if __name__=='__main__':main()
