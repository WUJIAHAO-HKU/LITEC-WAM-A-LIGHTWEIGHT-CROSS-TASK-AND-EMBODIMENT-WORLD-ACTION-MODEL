"""Report per-joint and moving-window errors; training-set audit, not success rate."""
import argparse
import json
from pathlib import Path
import torch
from multitask_data import RealDataset
from train_multitask import load_policy
from train_tape_episodes import episode_pairs
from so101_wam import JOINTS, SIDES, denormalize


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','checkpoint','output'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    model,_=load_policy(args.checkpoint)
    model.eval()
    data=RealDataset(args.cache)
    results={}
    for i,ep in enumerate(data.episodes):
        pairs=episode_pairs(data,[i])
        errors=[]; still=[]; motion=[]; grip=[]
        for start in range(0,len(pairs),32):
            v,s,t,a,_,_=data.batch(pairs[start:start+32])
            pred=model.flow_prediction(model(v,s,t))
            err=(denormalize(pred)-denormalize(a)).abs()
            displacement=(denormalize(a)-denormalize(s[:,-1,None])).abs()
            errors.append(err.cpu())
            still.append(displacement.cpu())
            motion.append((displacement.amax((1,2))>3).cpu())
            grip.append((displacement[:,:,[5,11]].amax((1,2))>3).cpu())
        e=torch.cat(errors); b=torch.cat(still); m=torch.cat(motion); g=torch.cat(grip)
        names=[side+'/'+joint for side in SIDES for joint in JOINTS]
        results[ep['recording']]={
            'windows':len(e),
            'first_step_joint_mae':dict(zip(names,e[:,0].mean(0).tolist())),
            'first_step_joint_p95':dict(zip(names,torch.quantile(e[:,0],.95,dim=0).tolist())),
            'moving_windows':int(m.sum()),
            'moving_action_mae':e[m].mean().item() if m.any() else None,
            'moving_hold_position_mae':b[m].mean().item() if m.any() else None,
            'gripper_change_windows':int(g.sum()),
            'gripper_change_mae':e[g][...,[5,11]].mean().item() if g.any() else None,
            'gripper_change_hold_position_mae':b[g][...,[5,11]].mean().item() if g.any() else None}
    report={'scope':'Full-fit training-window diagnostic; no real-world success measured',
            'moving_window_definition':'Any target joint differs from current state by >3 native control units over the action chunk',
            'episodes':results}
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
