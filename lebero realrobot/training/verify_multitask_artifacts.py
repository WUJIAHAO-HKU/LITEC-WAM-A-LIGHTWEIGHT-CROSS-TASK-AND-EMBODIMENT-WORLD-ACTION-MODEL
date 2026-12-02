"""Audit stored synthetic examples and cold-load raw-image inference, without robot access."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import normalize,JOINTS,SIDES,denormalize
from multitask_data import RealDataset
from train_multitask import load_policy


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--data-root',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    data=RealDataset(args.run/'real_cache.pt')
    synthetic=torch.load(args.run/'synthetic'/'synthetic.pt',map_location='cpu',weights_only=False)
    if synthetic['split']!='train' or synthetic['success_labels_provided']:
        raise AssertionError('Invalid synthetic provenance')
    for row in synthetic['rows']:
        ep=data.episodes[row['source_episode']]
        assert row['source_frame'] in ep['splits']['train']
        expected={'visual':(5,2,776),'state':(5,12),'action':(8,12),'future':(8,2,776),'next_state':(8,12)}
        for key,shape in expected.items():
            assert tuple(row[key].shape)==shape,(key,row[key].shape)
            assert torch.isfinite(row[key]).all()
        assert row['action'].abs().max()<=1.00001
        assert row['state'].abs().max()<=1.00001
    checks=[]
    for method in ('teacher','self_trained'):
        checkpoint=args.run/f'{method}_s0'/'best.pt'
        if not checkpoint.exists(): continue
        model,_=load_policy(checkpoint); model.eval()
        for episode_id,ep in enumerate(data.episodes):
            info=data.payload['manifest']['episodes'][episode_id]
            folder=args.data_root/ep['recording']
            rows=[json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
            frame=ep['splits']['train'][len(ep['splits']['train'])//2]
            history=rows[frame-4:frame+1]
            views=[]
            for role in info['views']:
                images=[]
                for row in history:
                    raw=cv2.imdecode(np.fromfile(folder/row['images'][role],dtype=np.uint8),cv2.IMREAD_COLOR)
                    assert raw is not None
                    images.append(cv2.cvtColor(cv2.resize(raw,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
                images=torch.from_numpy(np.stack(images)).cuda().permute(0,3,1,2).float()/127.5-1
                views.append(model.backbone.visual(images))
            visual=torch.stack(views,1)[None]
            states=normalize(torch.tensor([[r['follower_actual'][s][j] for s in SIDES for j in JOINTS] for r in history],device='cuda'))[None]
            task=torch.tensor([episode_id],device='cuda')
            actual,world=model.paired_prediction(visual,states,task)
            v,s,t,*_=data.batch([(episode_id,frame)])
            expected,_=model.paired_prediction(v,s,t)
            difference=float((denormalize(actual)-denormalize(expected)).abs().max())
            if difference>.05: raise AssertionError(f'Raw RGB and cache inference differ: {difference}')
            checks.append({'method':method,'task':ep['task'],'frame':frame,
                           'maximum_native_difference':difference,'action_shape':list(actual.shape),
                           'future_shape':list(world['future'].shape)})
        del model; torch.cuda.empty_cache()
    report={'synthetic_windows_checked':len(synthetic['rows']),'source_split_leakage':False,
            'raw_rgb_checks':checks,'robot_commands_sent':False}
    (args.run/'artifact_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__': main()
