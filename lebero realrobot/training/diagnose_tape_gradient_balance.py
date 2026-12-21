"""Measure weighted action/world gradient conflict without any optimizer updates."""
import json
from pathlib import Path
import torch
from train_multitask import load_policy
from train_tape_spatial import SpatialData


def main():
    root=Path(__file__).resolve().parent
    output=root/'tape_camera_shift_20260919_v1/gradient_balance_with_domain_v2.json'
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.35)
    data=SpatialData(root/'tape_in_three_episodes_20260919_v1/real_cache.pt',
        root/'tape_spatial_maps_20260919.pt',root/'tape_camera_shift_maps_20260919_v1.pt',
        root/'tape_idle_training_intervals.json')
    pairs=[]
    for ep in range(3):
        lo,hi=data.fit_bounds(ep)
        for i in range(12):pairs.append((ep,lo+int((hi-lo-1)*i/11)))
    results=[]
    for folder in ('tape_scene_feasible_20260919_v1','tape_camera_shift_20260919_v1'):
        model,_=load_policy(root/folder/'best.pt');model.train()
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        params=[p for _,p in named]
        clean_grad=None
        for variant in (-1,6,8):
            torch.manual_seed(0)
            batch=data.appearance_batch(pairs,[variant]*len(pairs))
            losses=model.objective(*batch)
            action=(losses['flow']+3*losses['anchor']+2*losses['gripper']+30*losses['endpoint']+
                    20*losses['endpoint_gripper']+30*losses['first']+100*losses['domain'])
            world=20*losses['world']+10*losses['state']
            torch.testing.assert_close(action+world,losses['total'])
            ag=torch.autograd.grad(action,params,retain_graph=True,allow_unused=True)
            wg=torch.autograd.grad(world,params,allow_unused=True)
            combined=[None if a is None and w is None else (w if a is None else a if w is None else a+w)
                      for a,w in zip(ag,wg)]
            if variant==-1:clean_grad=combined
            groups={}
            for group in ('spatial','other'):
                ids=[i for i,(name,_) in enumerate(named) if name.startswith('spatial_observation_adapter.')==(group=='spatial')]
                def total(items):
                    return torch.stack(items).sum() if items else torch.tensor(0.,device='cuda')
                a2=total([ag[i].square().sum() for i in ids if ag[i] is not None])
                w2=total([wg[i].square().sum() for i in ids if wg[i] is not None])
                dot=total([(ag[i]*wg[i]).sum() for i in ids if ag[i] is not None and wg[i] is not None])
                groups[group]={'action_grad_norm':float(a2.sqrt()),'world_grad_norm':float(w2.sqrt()),
                               'cosine':float(dot/(a2*w2).sqrt().clamp_min(1e-20))}
                c2=total([clean_grad[i].square().sum() for i in ids if clean_grad[i] is not None])
                v2=total([combined[i].square().sum() for i in ids if combined[i] is not None])
                cv=total([(clean_grad[i]*combined[i]).sum() for i in ids if clean_grad[i] is not None and combined[i] is not None])
                groups[group].update(clean_vs_current_total_cosine=float(cv/(c2*v2).sqrt().clamp_min(1e-20)),
                                     current_to_clean_total_norm_ratio=float(v2.sqrt()/c2.sqrt().clamp_min(1e-20)))
            row={'checkpoint':folder,'variant':variant,'windows':len(pairs),
                 'weighted_action_loss':float(action),'weighted_world_loss':float(world),'groups':groups}
            results.append(row);print(json.dumps(row),flush=True)
            assert all(p.grad is None for p in model.backbone.parameters())
        del model
    output.write_text(json.dumps({'scope':'Gradient diagnosis on real-label windows; no optimizer steps or robot commands',
        'live_scene_labels_invented':False,'results':results},indent=2))


if __name__=='__main__':main()
