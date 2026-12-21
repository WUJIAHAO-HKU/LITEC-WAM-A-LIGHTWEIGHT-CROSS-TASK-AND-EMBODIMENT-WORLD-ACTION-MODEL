"""Offline, matched-window camera ablations. No robot commands or action clipping."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from so101_wam import denormalize


def classify(spec):
    if spec['split']=='dev':return 'unseen_combined'
    g,w=spec['global_view'],spec['wrist_view']
    neutral=dict(gain=1.,gamma=1.,contrast=1.,dx=0,dy=0,warmth=0.,gradient=0.)
    if w==neutral:
        return 'global_shift' if g['dx'] or g['dy'] else 'global_light'
    if g==neutral:
        return 'wrist_shift' if w['dx'] or w['dy'] else 'wrist_light'
    return 'train_combined'


@torch.inference_mode()
def evaluate_actions(model,data,variant):
    entries=[]
    for i,ep in enumerate(data.episodes):
        pairs=[(i,t) for t in range(data.c-1,len(ep['state'])-data.h)]
        errors=[];overs=[]
        for k in range(0,len(pairs),64):
            group=pairs[k:k+64]
            v,s,task,a,f,q,sp=(data.batch(group) if variant is None else data.appearance_batch(group,[variant]*len(group)))
            pred=model.flow_prediction(model(v,s,task,spatial=sp))
            errors.append((denormalize(pred)-denormalize(a)).abs().cpu())
            scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
            overs.append((torch.relu(pred.abs()-1)*scale).amax((1,2)).cpu())
        e=torch.cat(errors);o=torch.cat(overs)
        entries.append(dict(recording=ep['recording'],mae=float(e.mean()),first=float(e[:,0].mean()),
                            grip=float(e[...,[5,11]].mean()),max_over=float(o.max()),
                            violating_chunks=int((o>0).sum()),windows=len(pairs)))
    return dict(episodes=entries,mae=float(np.mean([e['mae'] for e in entries])),
                first=float(np.mean([e['first'] for e in entries])),
                grip=float(np.mean([e['grip'] for e in entries])),max_over=max(e['max_over'] for e in entries),
                violating_chunks=sum(e['violating_chunks'] for e in entries))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','robust','cache','spatial','appearance','output'):p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=SpatialData(args.cache,args.spatial,args.appearance)
    model,_=load_policy(args.base);model.eval();model.requires_grad_(False)
    original={k:v.cpu().clone() for k,v in model.state_dict().items()}
    robust=torch.load(args.robust,map_location='cpu',weights_only=False)['model']
    if set(original)!=set(robust) or not all(torch.equal(original[k],robust[k]) for k in original if not k.startswith('spatial_observation_adapter.')):
        raise ValueError('Not an isolated visual-adapter comparison')
    result=dict(scope='Offline matched real-demo labels; no physical success rate',robot_commands_sent=False,models={})
    for name,branches in [('original',()),('both_updated',(0,1)),('global_only_updated',(0,)),('wrist_only_updated',(1,))]:
        state={k:(robust[k] if any(k.startswith(f'spatial_observation_adapter.{i}.') for i in branches) else original[k]) for k in original}
        model.load_state_dict(state,strict=True)
        values={'clean':evaluate_actions(model,data,None)};groups={}
        for i,spec in enumerate(data.appearance['transforms']):
            family=classify(spec)
            if family=='train_combined':continue
            values[str(i)]=evaluate_actions(model,data,i)
            groups.setdefault(family,[]).append(values[str(i)])
        summary={k:dict(mae=float(np.mean([e['mae'] for e in v])),first=float(np.mean([e['first'] for e in v])),
                        max_over=max(e['max_over'] for e in v),violating_chunks=sum(e['violating_chunks'] for e in v),variants=len(v)) for k,v in groups.items()}
        result['models'][name]=dict(variants=values,summary=summary)
        temp=args.output.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2));temp.replace(args.output)
        print(json.dumps(dict(model=name,clean=values['clean']['mae'],summary=summary)),flush=True)
    print('COMPLETE',args.output,flush=True)


if __name__=='__main__':main()
