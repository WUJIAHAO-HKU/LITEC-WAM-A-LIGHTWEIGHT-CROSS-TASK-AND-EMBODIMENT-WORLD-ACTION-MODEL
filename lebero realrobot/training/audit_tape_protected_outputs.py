"""Check individual clean action predictions, not just averaged retention metrics."""
import argparse
import json
from pathlib import Path
import torch
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from so101_wam import denormalize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','candidate','cache','spatial','output'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.15)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=SpatialData(args.cache,args.spatial)
    model,base=load_policy(args.base);model.eval()
    candidate=torch.load(args.candidate,map_location='cpu',weights_only=False)
    changed=[k for k,v in base['model'].items() if not torch.equal(v,candidate['model'][k])]
    allowed=[f'spatial_observation_adapter.{i}.0.weight' for i in range(2)]
    if not set(changed)<=set(allowed):raise ValueError('Unexpected modified module')
    @torch.inference_mode()
    def predict():
        result=[]
        for i,ep in enumerate(data.episodes):
            pairs=[(i,t) for t in range(data.c-1,len(ep['state'])-data.h)]
            values=[]
            for k in range(0,len(pairs),64):
                v,s,task,a,f,q,sp=data.batch(pairs[k:k+64])
                values.append(denormalize(model.flow_prediction(model(v,s,task,spatial=sp))).cpu())
            result.append(torch.cat(values))
        return result
    reference=predict();model.load_state_dict(candidate['model'],strict=True);current=predict()
    episodes=[]
    for ep,a,b in zip(data.episodes,reference,current,strict=True):
        d=(a-b).abs()
        episodes.append(dict(recording=ep['recording'],windows=len(a),max_action_change_native=float(d.max()),
                             mean_action_change_native=float(d.mean())))
    maximum=max(x['max_action_change_native'] for x in episodes)
    result=dict(candidate_step=candidate['step'],changed_parameters=changed,episodes=episodes,
        max_action_change_native=maximum,numerical_response_check_passed=maximum<=1e-3,
        scope='All cached original windows, no new-scene or physical success claim',robot_commands_sent=False)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    if maximum>1e-3:raise RuntimeError('Clean action response drift exceeds numerical check')


if __name__=='__main__':main()
