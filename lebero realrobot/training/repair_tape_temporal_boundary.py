"""Real-demo training plus unlabelled scene boundary calibration; no commands."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train_multitask import load_policy
from train_tape_spatial import SpatialData
from tape_time_adapter import TimeAwareTapePolicy
from tape_temporal_data import TemporalData
from train_tape_temporal import evaluate,legacy_parity
from audit_temporal_shadow import scene_prediction,metrics
from cache_timestamped_shadow import tensor_digest
from tape_scene_constraints import domain_penalty


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('adapter','scene','cache','spatial','data-root','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--eval-every',type=int,default=250)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(71);rng=np.random.default_rng(71)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.30)
    parent=torch.load(a.adapter,map_location='cpu',weights_only=False)
    base,_=load_policy(parent['source_checkpoint'])
    frozen={k:v.detach().cpu().clone() for k,v in base.state_dict().items()}
    model=TimeAwareTapePolicy(base,parent['width']).cuda().eval();model.adapter.load_state_dict(parent['adapter'])
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root)
    scene=torch.load(a.scene,map_location='cpu',weights_only=False)
    if scene['schema']!='timestamped_unlabelled_shadow_v1' or scene['has_action_labels'] is not False:
        raise ValueError('Unlabelled observations required')
    if any(k in scene for k in ('actions','future','target_actions')):raise ValueError('No invented action labels allowed')
    if tensor_digest(base.backbone.state_dict())!=scene['backbone_digest']:raise ValueError('Encoder mismatch')
    sv,ss,ssp,sdt=[scene[k].cuda().float() for k in ('visual','state','spatial','timing')]
    profile_pairs={name:sorted(plans) for name,plans in temporal.plans.items()}
    profiles=['recorded','train_6_10','train_8_6','train_drop']
    audits=['recorded','train_6_10','dev_6p5_9','dev_9_7p5_drop']
    audit_pairs={name:[pairs[i] for i in np.linspace(0,len(pairs)-1,min(256,len(pairs)),dtype=int)] for name,pairs in profile_pairs.items()}
    baseline={name:evaluate(model,temporal,audit_pairs[name],name) for name in audits}
    scene_baseline=metrics(scene_prediction(model,scene),scene['state'])
    cfg=dict(source_adapter=str(a.adapter),calibration_scene=str(a.scene),
             scene_has_action_labels=False,scene_is_training_data=True,fresh_validation_required=True,
             baseline=baseline,scene_baseline=scene_baseline,raw_output_clipping=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(cfg,indent=2))
    print('BASELINE '+json.dumps(cfg),flush=True)
    opt=torch.optim.AdamW(model.adapter.parameters(),lr=3e-5,weight_decay=1e-5)
    hard={name:[] for name in profiles};best=None
    for step in range(1,a.steps+1):
        profile=profiles[(step-1)%len(profiles)];pool=profile_pairs[profile]
        pairs=[pool[int(i)] for i in rng.integers(0,len(pool),64)]
        if hard[profile]:pairs[:16]=[hard[profile][int(i)] for i in rng.integers(0,len(hard[profile]),16)]
        v,s,t,act,f,q,sp,dt=temporal.batch(pairs,profile)
        pred,out=model(v,s,t,sp,dt)
        forecast=base.world(v,s,t,act,out['context'])
        with torch.no_grad():
            cv,cs,ct,ca,cf,cq,csp=data.batch(pairs)
            teacher=base(cv,cs,ct,spatial=csp)
            violations=torch.relu(pred.abs()-1).amax((1,2)).cpu().numpy()
            candidates=[pair for pair,violation in zip(pairs,violations) if violation>0]
            hard[profile]=list(dict.fromkeys(hard[profile]+candidates))[-256:]
        ids=torch.as_tensor(rng.integers(0,len(ss),24),device='cuda')
        scene_pred,_=model(sv[ids],ss[ids],torch.ones(len(ids),device='cuda',dtype=torch.long),ssp[ids],sdt[ids])
        real_boundary=domain_penalty(pred,reduction='peak',margin_native=.15)
        scene_boundary=domain_penalty(scene_pred,reduction='peak',margin_native=.25)
        fit=(F.l1_loss(pred,act)+F.l1_loss(pred[:,0],act[:,0])+2*F.l1_loss(pred[...,[5,11]],act[...,[5,11]])+
             5*F.mse_loss(out['context'],teacher['context'])+
             20*F.mse_loss(forecast['future'],f)+10*F.mse_loss(forecast['next_state'],q))
        loss=fit+50000*real_boundary+50000*scene_boundary
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.adapter.parameters(),1.);opt.step()
        if step%a.eval_every==0 or step==a.steps:
            stats={name:evaluate(model,temporal,audit_pairs[name],name) for name in audits}
            sm=metrics(scene_prediction(model,scene),scene['state'])
            precision_ok=all(stats[n][k]<=baseline[n][k]+1e-4 for n in audits for k in ('action_mae','first_mae','gripper_mae'))
            item=dict(step=step,loss=float(loss),metrics=stats,calibration=sm,
                      matched_precision_gate_passed=precision_ok,robot_commands_sent=False)
            with (a.output/'metrics.jsonl').open('a') as outlog:outlog.write(json.dumps(item)+'\n')
            print(json.dumps(item),flush=True)
            pack=dict(schema='tape_time_adapter_v1_NOT_DEPLOYABLE',step=step,source_checkpoint=parent['source_checkpoint'],
                      source_step=parent['source_step'],adapter=model.adapter.state_dict(),width=parent['width'],
                      timing_columns=7,metrics=stats,optimizer=opt.state_dict(),execution_authorized=False,
                      calibration_scene=str(a.scene),fresh_validation_required=True)
            tmp=a.output/'adapter.tmp';torch.save(pack,tmp);tmp.replace(a.output/'last_adapter_NOT_DEPLOYABLE.pt')
            key=(sm['max_overshoot_native'],sum(stats[n]['action_mae'] for n in audits))
            if best is None or key<best:
                best=key;torch.save(pack,a.output/'best_boundary_NOT_DEPLOYABLE.pt')
    all_pairs=[(i,t) for i,e in enumerate(data.episodes) for t in range(data.c-1,len(e['state'])-data.h)]
    parity=legacy_parity(model,data,all_pairs)
    unchanged=all(torch.equal(v.detach().cpu(),frozen[k]) for k,v in base.state_dict().items())
    full={name:evaluate(model,temporal,profile_pairs[name],name) for name in audits}
    report=dict(step=a.steps,base_bitwise_unchanged=unchanged,legacy_full_windows=len(all_pairs),
                legacy_max_delta_native=parity,full_valid_metrics=full,calibration=sm,
                fresh_validation_required=True,execution_authorized=False)
    (a.output/'final_audit.json').write_text(json.dumps(report,indent=2))
    if not unchanged or parity>1e-4:raise RuntimeError('Frozen base/legacy output mismatch')
    print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__':main()
