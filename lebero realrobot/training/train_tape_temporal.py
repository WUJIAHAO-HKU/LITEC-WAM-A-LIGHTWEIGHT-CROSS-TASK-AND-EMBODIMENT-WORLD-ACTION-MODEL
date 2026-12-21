"""Frozen-policy temporal adaptation, never auto-deployed and no robot imports."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from so101_wam import denormalize
from tape_time_adapter import TimeAwareTapePolicy
from tape_temporal_data import TemporalData,PROFILES


@torch.no_grad()
def evaluate(model,temporal,pairs,profile):
    errors=[];over=[];first=[];grip=[]
    for start in range(0,len(pairs),64):
        batch=temporal.batch(pairs[start:start+64],profile)
        v,s,t,a,f,q,sp,dt=batch
        pred,_=model(v,s,t,sp,dt)
        error=(denormalize(pred)-denormalize(a)).abs()
        errors.append(error.flatten().cpu());first.append(error[:,0].flatten().cpu())
        grip.append(error[...,[5,11]].flatten().cpu())
        scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
        over.append((torch.relu(pred.abs()-1)*scale).amax((1,2)).cpu())
    o=torch.cat(over)
    return dict(windows=len(pairs),action_mae=float(torch.cat(errors).mean()),
                first_mae=float(torch.cat(first).mean()),gripper_mae=float(torch.cat(grip).mean()),
                max_domain_overshoot_native=float(o.max()),domain_violating_chunks=int((o>0).sum()))


@torch.no_grad()
def legacy_parity(model,data,pairs):
    maximum=0.
    for start in range(0,len(pairs),64):
        v,s,t,a,f,q,sp=data.batch(pairs[start:start+64])
        ref=model.base.flow_prediction(model.base(v,s,t,spatial=sp))
        pred,_=model(v,s,t,sp,torch.zeros((*v.shape[:2],7),device=v.device))
        maximum=max(maximum,float((denormalize(pred)-denormalize(ref)).abs().max()))
    return maximum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','cache','spatial','data-root','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--eval-every',type=int,default=250)
    args=p.parse_args()
    if args.steps<=0 or args.batch<=0 or args.eval_every<=0:raise ValueError('Invalid budget')
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.30)
    base,saved=load_policy(args.source)
    model=TimeAwareTapePolicy(base).cuda().eval()
    frozen={k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    data=SpatialData(args.cache,args.spatial)
    temporal=TemporalData(data,args.data_root)
    all_pairs=[(i,t) for i,e in enumerate(data.episodes) for t in range(data.c-1,len(e['state'])-data.h)]
    common=sorted(set.intersection(*(set(x) for x in temporal.plans.values())))
    print('TIMING_COVERAGE '+json.dumps(dict(all_windows=len(all_pairs),common_windows=len(common),
          valid_by_profile={k:len(v) for k,v in temporal.plans.items()},rejections=temporal.rejections)),flush=True)
    if any(len(x)<len(all_pairs)*.5 for x in temporal.plans.values()):
        raise ValueError('A timing profile has fewer than half of windows eligible; inspect coverage')
    # Development uses unseen thinning schedules, NOT unseen demonstrations.
    rng=np.random.default_rng(42)
    audit_profiles=['recorded','train_6_10','dev_6p5_9','dev_9_7p5_drop']
    profile_pairs={name:sorted(plans) for name,plans in temporal.plans.items()}
    audit_pairs={name:[pairs[i] for i in np.linspace(0,len(pairs)-1,min(256,len(pairs)),dtype=int)]
                 for name,pairs in profile_pairs.items()}
    baseline={name:evaluate(model,temporal,audit_pairs[name],name) for name in audit_profiles}
    # Guard against accidental time-warping of action labels or future leakage.
    for name in PROFILES:
        probe=profile_pairs[name][:8]
        original=data.batch(probe);changed=temporal.batch(probe,name)
        if any(not torch.equal(original[k],changed[k]) for k in (2,3,4,5)):
            raise RuntimeError('Task/action/future labels changed during timing augmentation')
        for pair in probe:
            plan=temporal.plans[name][pair]
            if max(plan['state']+plan['camera'][0]+plan['camera'][1])>pair[1]:
                raise RuntimeError('Future observation leakage')
    parity=legacy_parity(model,data,all_pairs)
    if parity>1e-4:raise RuntimeError('Initial legacy output mismatch')
    scope=dict(source=str(args.source),source_step=saved.get('step'),profiles=PROFILES,
               adapter_parameters=sum(x.numel() for x in model.adapter.parameters()),
               all_windows=len(all_pairs),common_windows=len(common),
               valid_by_profile={k:len(v) for k,v in profile_pairs.items()},
               audit_windows={k:len(v) for k,v in audit_pairs.items()},
               rejected_windows=temporal.rejections,baseline=baseline,initial_legacy_max_delta=parity,
               base_frozen=True,action_labels_and_horizon_unchanged=True,
               evaluation_scope='Same four fitted demos, new timing schedules; NOT new-scene or physical success',
               automatic_deployment=False,robot_commands_sent=False)
    (args.output/'scope.json').write_text(json.dumps(scope,indent=2))
    print('BASELINE '+json.dumps(scope),flush=True)
    opt=torch.optim.AdamW(model.adapter.parameters(),lr=1e-4,weight_decay=1e-5)
    train_profiles=['recorded','train_6_10','train_8_6','train_drop']
    latest=None
    for step in range(1,args.steps+1):
        profile=train_profiles[(step-1)%len(train_profiles)]
        pool=profile_pairs[profile]
        pairs=[pool[int(i)] for i in rng.integers(0,len(pool),args.batch)]
        v,s,t,a,f,q,sp,dt=temporal.batch(pairs,profile)
        pred,out=model(v,s,t,sp,dt)
        forecast=base.world(v,s,t,a,out['context'])
        with torch.no_grad():
            cv,cs,ct,ca,cf,cq,csp=data.batch(pairs)
            teacher=base(cv,cs,ct,spatial=csp)
        loss=(F.l1_loss(pred,a)+F.l1_loss(pred[:,0],a[:,0])+
              2*F.l1_loss(pred[...,[5,11]],a[...,[5,11]])+
              5*F.mse_loss(out['context'],teacher['context'])+
              20*F.mse_loss(forecast['future'],f)+10*F.mse_loss(forecast['next_state'],q)+
              1000*torch.relu(pred.abs()-1).square().mean())
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.adapter.parameters(),1.);opt.step()
        if step%args.eval_every==0 or step==args.steps:
            latest={name:evaluate(model,temporal,audit_pairs[name],name) for name in audit_profiles}
            record=dict(step=step,loss=float(loss),metrics=latest,robot_commands_sent=False)
            with (args.output/'metrics.jsonl').open('a') as out:out.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            # Small adapter-only checkpoint cannot be loaded by legacy controllers.
            tmp=args.output/'adapter.tmp'
            torch.save(dict(schema='tape_time_adapter_v1_NOT_DEPLOYABLE',step=step,
                            source_checkpoint=str(args.source),source_step=saved.get('step'),
                            adapter=model.adapter.state_dict(),width=64,timing_columns=7,
                            metrics=latest,optimizer=opt.state_dict(),execution_authorized=False),tmp)
            tmp.replace(args.output/'last_adapter_NOT_DEPLOYABLE.pt')
    unchanged=all(torch.equal(v.detach().cpu(),frozen[k]) for k,v in base.state_dict().items())
    parity=legacy_parity(model,data,all_pairs)
    final={name:evaluate(model,temporal,profile_pairs[name],name) for name in audit_profiles}
    report=dict(step=args.steps,base_bitwise_unchanged=unchanged,
                legacy_full_windows=len(all_pairs),legacy_max_delta_native=parity,
                final_all_valid_windows_by_profile=final,execution_authorized=False,
                scope=scope['evaluation_scope'])
    (args.output/'final_audit.json').write_text(json.dumps(report,indent=2))
    if not unchanged or parity>1e-4:raise RuntimeError('Frozen/legacy parity failed')
    print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':main()
