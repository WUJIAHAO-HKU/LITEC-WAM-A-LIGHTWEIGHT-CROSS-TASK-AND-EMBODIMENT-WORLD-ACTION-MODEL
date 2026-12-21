"""Compare raw learned actions on saved real observations; no clipping or I/O."""
import argparse
import json
from pathlib import Path
import torch
from train_multitask import load_policy
from tape_time_adapter import TimeAwareTapePolicy
from so101_wam import denormalize
from cache_timestamped_shadow import tensor_digest


@torch.no_grad()
def scene_prediction(model,scene):
    pred=[]
    for start in range(0,len(scene['state']),32):
        v,s,sp,dt=[scene[k][start:start+32].cuda().float() for k in ('visual','state','spatial','timing')]
        t=torch.ones(len(s),device=s.device,dtype=torch.long)
        pred.append(model(v,s,t,sp,dt)[0].cpu())
    return torch.cat(pred)


def metrics(pred,state):
    raw=denormalize(pred);current=denormalize(state[:,-1]);delta=raw-current[:,None]
    scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
    over=torch.relu(pred.abs()-1)*scale
    i,h,j=map(int,torch.unravel_index(over.argmax(),over.shape))
    return dict(samples=len(pred),max_overshoot_native=float(over.max()),
                violating_chunks=int((over.amax((1,2))>0).sum()),
                max_first_delta_native=float(delta[:,0].abs().max()),
                max_chunk_delta_native=float(delta.abs().max()),
                max_adjacent_action_delta_native=float(raw.diff(dim=1).abs().max()),
                max_consecutive_proposal_change_native=float(raw[:,0].diff(dim=0).abs().max()) if len(raw)>1 else 0.,
                worst=dict(sample=i,horizon=h,joint=j,raw=float(raw[i,h,j])),
                first_action_delta_mean_native=delta[:,0].mean(0).tolist(),
                first_action_delta_min_native=delta[:,0].amin(0).tolist(),
                first_action_delta_max_native=delta[:,0].amax(0).tolist())


def main():
    p=argparse.ArgumentParser()
    for k in ('scene','adapter','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    pack=torch.load(a.adapter,map_location='cpu',weights_only=False)
    scene=torch.load(a.scene,map_location='cpu',weights_only=False)
    if scene['schema']!='timestamped_unlabelled_shadow_v1' or scene['has_action_labels'] is not False:raise ValueError('Bad scene')
    base,_=load_policy(pack['source_checkpoint'])
    if tensor_digest(base.backbone.state_dict())!=scene['backbone_digest']:raise ValueError('Different visual encoder')
    model=TimeAwareTapePolicy(base,pack['width']).cuda().eval()
    before=scene_prediction(model,scene)
    model.adapter.load_state_dict(pack['adapter'])
    after=scene_prediction(model,scene)
    result=dict(adapter=str(a.adapter),scene=str(a.scene),source_without_timing_adapter=metrics(before,scene['state']),
                candidate=metrics(after,scene['state']),execution_authorized=False,
                scope='Saved observed inputs; no action labels or success measurements')
    a.output.write_text(json.dumps(result,indent=2))
    torch.save(dict(raw_prediction=after,raw_source_prediction=before,frames=scene['frames']),a.output.with_suffix('.pt'))
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
