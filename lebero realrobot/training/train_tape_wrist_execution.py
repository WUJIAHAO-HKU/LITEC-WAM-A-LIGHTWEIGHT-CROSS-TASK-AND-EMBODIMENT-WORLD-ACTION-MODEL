"""Targeted wrist-head fit + approximate causal execution-response diagnosis.

No online control. Shared policy and other 11 joints unchanged. Future measured
states are labels for the execution diagnostic only, never action-head inputs.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from tape_gripper_residual import causal_features,timing_gate
from tape_wrist_execution import WristResidual,actuator_features


def fit_execution(data,rows,output):
    pools={0:[],1:[]};joint_names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper']
    for ei,(ep,rs) in enumerate(zip(data.episodes,rows)):
        q=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in joint_names] for r in rs])
        u=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in joint_names] for r in rs])
        times=np.array([r['sampled_monotonic'] for r in rs]);split=ep['frame_split'].cpu().numpy()
        for t in range(2,len(q)-1):
            for k in pools:
                if np.all(split[t-2:t+2]==k):
                    pools[k].append((actuator_features(q,u,times,t),q[t+1]-q[t],u[t]-q[t],ei))
    tr,dv=pools[0],pools[1]
    if not tr or not dv:raise ValueError('No purged execution train/dev pairs')
    x=np.stack([v[0] for v in tr]);y=np.stack([v[1] for v in tr]);xd=np.stack([v[0] for v in dv]);yd=np.stack([v[1] for v in dv])
    weights=[]
    for j in range(12):weights.append(np.linalg.solve(x[:,j].T@x[:,j]+np.eye(x.shape[-1]),x[:,j].T@y[:,j]))
    weights=np.array(weights);pred=np.einsum('njd,jd->nj',xd,weights)
    instant=np.stack([v[2] for v in dv]);episode=np.array([v[3] for v in dv])
    def metric(mask):
        return {k:dict(mae=float(np.abs(p[mask]-yd[mask]).mean()),joint_mae=np.abs(p[mask]-yd[mask]).mean(0).tolist())
                for k,p in [('hold_current_state',np.zeros_like(yd)),('instant_goal_reached',instant),('causal_ridge_response',pred)]}
    report=dict(scope='Approximate one-observation-ahead response, reused-demo dev. Host row times lack exact write timing; NOT certified latency compensation.',
        train_samples=len(tr),dev_samples=len(dv),aggregate=metric(np.ones(len(dv),dtype=bool)),
        episode={ep['recording']:metric(episode==ei) for ei,ep in enumerate(data.episodes) if (episode==ei).any()},
        coefficients=weights.tolist(),action_labels_shifted=False,execution_authorized=False)
    (output/'execution_response.json').write_text(json.dumps(report,indent=2))
    print('EXECUTION',json.dumps({k:v['mae'] for k,v in report['aggregate'].items()}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=5000)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    cfg=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve=lambda x:(root/x).resolve()
    torch.set_num_threads(2);torch.manual_seed(2121);torch.cuda.set_per_process_memory_fraction(.60)
    rng=np.random.default_rng(2121)
    parent_path=resolve(cfg['parent']);parent=TimestampedTapeInference(parent_path,device='cuda').model.eval().requires_grad_(False)
    data=SpatialData(resolve(cfg['cache']),resolve(cfg['spatial']));temporal=TemporalData(data,resolve(cfg['data_root']));pools=make_pools(data,temporal)
    fit_execution(data,temporal.rows,args.output)
    def encode(pairs,name):
        fields={k:[] for k in ('features','base','target','gate','episode')}
        with torch.no_grad():
            for start in range(0,len(pairs),64):
                ids=pairs[start:start+64];v,s,t,a,_,_,sp,dt=get_batch(data,temporal,ids,name)
                b,out=parent(v,s,t,sp,dt)
                for k,val in dict(features=causal_features(out,s,dt),base=b,target=a,gate=timing_gate(dt),episode=torch.tensor([i for i,j in ids],device='cuda')).items():fields[k].append(val)
        return {k:torch.cat(v) for k,v in fields.items()}
    train={n:encode(pools[n]['train'],n) for n in ('recorded','train_6_10','train_8_6','train_drop')}
    dev={n:encode(pools[n]['dev'],n) for n in ('nominal','recorded','dev_6p5_9','dev_9_7p5_drop')}
    print('CACHED',flush=True)
    features=torch.cat([c['features'] for c in train.values()]);model=WristResidual(features.shape[-1]).cuda()
    model.mean.copy_(features.mean(0));model.std.copy_(features.std(0).clamp_min(.05))
    other=[j for j in range(12) if j!=9]
    @torch.no_grad()
    def evaluate():
        metrics={};checks=[]
        for name,c in dev.items():
            pred=model(c['base'],c['features'],c['gate'])
            if not torch.equal(pred[...,other],c['base'][...,other]):raise RuntimeError('Unrelated joint changed')
            e=(pred[...,9]-c['target'][...,9]).abs()*100;b=(c['base'][...,9]-c['target'][...,9]).abs()*100
            per={}
            for ei in c['episode'].unique().tolist():
                mask=c['episode']==ei
                per[str(ei)]=dict(first=float(e[mask,0].mean()),tail=float(e[mask,1:].mean()),all=float(e[mask].mean()))
                checks.extend([bool(e[mask,0].mean()<=b[mask,0].mean()+1e-5),bool(e[mask,1:].mean()<=b[mask,1:].mean()+1e-5)])
            over=(pred[...,9].abs()-1).clamp_min(0)*100;oldover=(c['base'][...,9].abs()-1).clamp_min(0)*100
            checks.append(bool((over<=oldover+1e-5).all()))
            metrics[name]=dict(first=float(e[:,0].mean()),tail=float(e[:,1:].mean()),all=float(e.mean()),
                horizon=e.mean(0).tolist(),baseline_horizon=b.mean(0).tolist(),episode=per,
                max_wrist_overshoot=float(over.max()),other_joints_bitwise_unchanged=True)
        objective=sum(v['all']+v['first'] for k,v in metrics.items() if k!='nominal')
        return metrics,all(checks),objective
    baseline,_,initial=evaluate();best=initial;best_step=0;best_ok=initial;eligible=None;stale=0
    meta=dict(parent=str(parent_path),trainable_parameters=sum(x.numel() for x in model.parameters()),
        normalization_fitted_on_train_only=True,inputs='Frozen causal world/action context, historical joint state and timing only',
        targets='Original a[t:t+8], no label shift; only right wrist_flex receives residual',
        development_scope='Reused demonstration blocks. Not independent generalization or robot success.',
        action_execution_consistency='Other 11 joints untouched; no live guard changes; future-world output still from parent, NOT corrected-action consistent.',
        execution_authorized=False,robot_commands_sent=False,baseline=baseline)
    (args.output/'scope.json').write_text(json.dumps(meta,indent=2))
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=4,factor=.5,min_lr=1e-6)
    def save(name,step,metrics):
        torch.save(dict(schema='right_wrist_residual_NOT_DEPLOYABLE',model={k:v.cpu().clone() for k,v in model.state_dict().items()},
            feature_dimension=features.shape[-1],step=step,parent=str(parent_path),metrics=metrics,
            execution_authorized=False,world_reconditioning_required=True),args.output/name)
    save('best_research_NOT_DEPLOYABLE.pt',0,baseline)
    losses=[]
    for step in range(1,args.steps+1):
        c=train[list(train)[(step-1)%len(train)]]
        ix=torch.as_tensor(rng.integers(len(c['base']),size=128),device='cuda')
        b=c['base'][ix];target=c['target'][ix,:,9]*100
        pred=model(b,c['features'][ix],c['gate'][ix])[...,9]*100
        err=(pred-target).abs();old=(b[...,9]*100-target).abs()
        # Optimize all steps and transitions; protect current-step accuracy.
        derivative=((pred[:,1:]-pred[:,:-1])-(target[:,1:]-target[:,:-1])).abs().mean()
        loss=err.mean()+2*err[:,0].mean()+.5*derivative+2*torch.relu(err-old).mean()+5*torch.relu(err[:,0]-old[:,0]).mean()
        loss+=10*torch.relu(pred.abs()-100).square().mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        if step%200 and step!=args.steps:continue
        metrics,ok,obj=evaluate();scheduler.step(obj)
        if obj<best-1e-6:best=obj;best_step=step;stale=0;save('best_research_NOT_DEPLOYABLE.pt',step,metrics)
        else:stale+=1
        if ok and obj<best_ok-1e-6:best_ok=obj;eligible=step;save('best_guarded_NOT_DEPLOYABLE.pt',step,metrics)
        row=dict(step=step,mean_train_loss=float(np.mean(losses)),objective=obj,initial_objective=initial,
            every_episode_first_tail_nonregression=ok,best_step=best_step,eligible_step=eligible,metrics=metrics)
        losses=[]
        with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
        save('last_NOT_DEPLOYABLE.pt',step,metrics)
        if step>=3000 and stale>=12:break
    result=dict(completed_steps=step,best_research_step=best_step,guarded_candidate_step=eligible,
        initial_objective=initial,best_objective=best,execution_authorized=False,other_joints_unchanged=True,
        real_success_rate=None,world_reconditioning_required=True)
    (args.output/'final_audit.json').write_text(json.dumps(result,indent=2));print('COMPLETE',json.dumps(result),flush=True)

if __name__=='__main__':main()
