"""Append verified real correction data; preserve all old cached tensors exactly."""
import argparse
import copy
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from audit_corrective_recording import audit,JOINTS,ROLES
from multitask_data import split_frames
from so101_wam import normalize
from train_multitask import load_policy
from train_so101_wam import atomic_save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('recording','old-cache','old-spatial','old-intervals','checkpoint','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    rows,meta,report=audit(args.recording)
    if max(v['receipt_age_max_s'] for v in report['views'].values())>.15:
        raise ValueError('Camera receipts exceed current training timing budget')
    if min(v['receipt_age_min_s'] for v in report['views'].values())<-.025:
        raise ValueError('Recorded post-state camera receipt mismatch needs review')
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    old=torch.load(args.old_cache,map_location='cpu',weights_only=False)
    spatial=torch.load(args.old_spatial,map_location='cpu',weights_only=False)
    if spatial['source_cache']!=str(args.old_cache):raise ValueError('Old cache pairing mismatch')
    if args.recording.name in [e['recording'] for e in old['episodes']]:raise ValueError('Duplicate episode')
    model,saved=load_policy(args.checkpoint);model.eval()
    if old['model_config']!=saved['model_config']:raise ValueError('Backbone architecture changed')
    q=torch.tensor([[r['follower_actual'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    a=torch.tensor([[r['follower_goal'][s][j] for s in ('left','right') for j in JOINTS] for r in rows])
    features=[];maps=[];pixels=[]
    with torch.no_grad():
        for role in ROLES:
            images=[cv2.cvtColor(cv2.imread(str(args.recording/r['images'][role])),cv2.COLOR_BGR2RGB) for r in rows]
            rgb=torch.from_numpy(np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in images])).permute(0,3,1,2)
            grid=torch.cat([model.backbone.visual.net(x.cuda().float()/127.5-1).cpu() for x in rgb.split(64)])
            mean=grid.mean((-2,-1));features.append(mean)
            maps.append((grid-mean[...,None,None]).half())
            pixels.append(torch.from_numpy(np.stack([cv2.resize(x,(128,128),interpolation=cv2.INTER_AREA) for x in images])).permute(0,3,1,2))
    labels,splits=split_frames(len(rows),old['context'],old['horizon'])
    spec={'task_id':1,'task':'tape_in','recording':args.recording.name,'views':list(ROLES),
          'physical_views':['global','wrist'],'expected_indices':[3,2]}
    episode={'task_id':1,'task':'tape_in','recording':args.recording.name,
        'visual':torch.stack(features,1),'pixels':torch.stack(pixels,1),
        'state':normalize(q),'action':normalize(a),'time':torch.tensor([r['t'] for r in rows],dtype=torch.float64),
        'frame_split':torch.from_numpy(labels),'splits':splits,'camera_audit':report['views'],
        'mapping':dict(zip(spec['physical_views'],spec['views']))}
    combined={**old,'episodes':[*old['episodes'],episode],'manifest':copy.deepcopy(old['manifest'])}
    combined['manifest']['episodes'].append(spec)
    combined['manifest']['scope']='Four real tape-in demonstrations including current-scene correction; not autonomous success trials.'
    cache=args.output/'real_cache.pt'
    merged_spatial={**spatial,'source_cache':str(cache),
        'episodes':[*spatial['episodes'],{'recording':args.recording.name,'spatial':torch.stack(maps,1)}]}
    intervals=json.loads(args.old_intervals.read_text())
    intervals['episodes'].append({'recording':args.recording.name,'total_frames':len(rows),
        'start_frame_inclusive':old['context']-1,'stop_frame_exclusive':len(rows)-old['horizon'],
        'visually_reviewed_frames':[0,180,300,382]})
    intervals['review']+=' New correction uses every valid causal window, with no idle trimming. Images visually reviewed; no robot-success labels inferred.'
    report.update({'original_episode_count':len(old['episodes']),'combined_episode_count':len(combined['episodes']),
        'new_valid_windows':len(rows)-old['horizon']-old['context']+1,
        'old_tensors_recomputed':False,'targets':'real same-frame commands; real next-frame states and frozen visual latents',
        'timestamp_caveat':'Some camera host receipts follow state sampling by up to one Windows clock tick; not sensor exposure times.'})
    atomic_save(combined,cache);atomic_save(merged_spatial,args.output/'spatial.pt')
    (args.output/'intervals.json').write_text(json.dumps(intervals,indent=2))
    (args.output/'manifest.json').write_text(json.dumps(combined['manifest'],indent=2))
    (args.output/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
