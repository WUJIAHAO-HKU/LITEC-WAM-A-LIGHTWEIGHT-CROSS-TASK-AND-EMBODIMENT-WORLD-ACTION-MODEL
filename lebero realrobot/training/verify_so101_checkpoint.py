"""Reload a trained checkpoint and check uncached RGB inference; no hardware I/O."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from infer_so101_wam import SO101Policy
from train_so101_wam import batch, evaluate
from so101_wam import denormalize, JOINTS, SIDES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--recording',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    policy=SO101Policy(args.run/'best_fullfit.pt')
    cache=torch.load(args.run/'feature_cache.pt',map_location='cuda',weights_only=False)
    data=(cache['visual'],cache['state'],cache['actions'])
    rows=[json.loads(x) for x in (args.recording/'trajectory.jsonl').read_text().splitlines() if x.strip()]
    c,h=policy.model.backbone.context_frames,policy.model.horizon
    ids=list(range(c-1,len(rows)-h))
    metrics=evaluate(policy.model,data,ids)
    policy.model.eval()
    # Independent raw-image frontend test across the entire sequence.
    frames=sorted(set(np.linspace(ids[0],ids[-1],16).astype(int).tolist()))
    examples=[]
    for frame in frames:
        history=rows[frame-c+1:frame+1]
        def images(role):
            result=[]
            for row in history:
                bgr=cv2.imread(str(args.recording/row['images'][role]))
                if bgr is None: raise ValueError('Missing RGB during inference check')
                result.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            return result
        states=[[row['follower_actual'][s][j] for s in SIDES for j in JOINTS] for row in history]
        actual,future=policy.predict(images('front'),images('right_wrist'),states)
        with torch.no_grad():
            v,s,a,f=batch(data,[frame],c,h)
            reference=denormalize(policy.model.flow_prediction(policy.model(v,s)))[0].cpu().numpy()
            reference=np.clip(reference,[-100,-100,-100,-100,-100,0]*2,[100]*12)
            label=denormalize(a)[0].cpu().numpy()
        difference=float(np.abs(actual-reference).max())
        if difference>.05: raise RuntimeError(f'Raw RGB/cache mismatch at frame {frame}: {difference}')
        examples.append({'frame':frame,'raw_rgb_vs_cache_max_abs':difference,
                         'mae_to_demo_goal':float(np.abs(actual-label).mean()),
                         'first_action':actual[0].tolist(),'latent_shape':list(future.shape)})
    squared=[]; baseline_first=[]; world_pred=[]; world_still=[]
    with torch.no_grad():
        for start in range(0,len(ids),64):
            v,s,a,f=batch(data,ids[start:start+64],c,h)
            out=policy.model(v,s)
            squared.append((policy.model.flow_prediction(out)-a).square().cpu())
            baseline_first.append((denormalize(out['current'][:,0])-denormalize(a[:,0])).abs().cpu())
            world_pred.append(F.smooth_l1_loss(out['future'],f,reduction='none').cpu())
            world_still.append(F.smooth_l1_loss(v[:,-1,0,None].expand_as(f),f,reduction='none').cpu())
    report={'checkpoint':str(args.run/'best_fullfit.pt'),'reload_metrics':metrics,
            'flow_endpoint_normalized_mse':torch.cat(squared).mean().item(),
            'first_step_persistence_native_mae':torch.cat(baseline_first).mean().item(),
            'world_prediction_huber':torch.cat(world_pred).mean().item(),
            'world_persistence_huber':torch.cat(world_still).mean().item(),
            'raw_rgb_examples':examples,'robot_commands_sent':False,
            'warning':'All metrics use the training trajectory. No closed-loop or generalization success claimed.'}
    (args.run/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='raw_rgb_examples'}))
    print('RAW_RGB_RELOAD_CHECKS_PASSED '+str(len(examples)))


if __name__=='__main__': main()
