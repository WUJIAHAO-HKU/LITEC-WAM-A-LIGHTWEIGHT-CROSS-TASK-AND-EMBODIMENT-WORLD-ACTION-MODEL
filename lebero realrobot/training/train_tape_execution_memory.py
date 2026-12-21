"""Offline causal execution-memory training; no robot or camera interfaces.

Original policy stays frozen. Only the small persistent memory is trained.
Current action labels NEVER enter memory input; prior delivered demo goals do.
Reported metrics reuse training episodes and are not closed-loop success.
"""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.nn.utils.rnn import pad_sequence
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import encode_rgb
from repair_tape_boundaries import precision_loss
from tape_execution_memory import ExecutionMemory,history_features,shifted_goals
from tape_sequence_progress import progression_losses,progression_metrics
from validate_command_future_feedback import metrics
from train_so101_wam import atomic_save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--eval-every',type=int,default=250)
    p.add_argument('--lr',type=float,default=1e-4)
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(2621);rng=np.random.default_rng(2621)
    policy,pack=load_candidate(a.checkpoint,'cuda');policy.eval().requires_grad_(False)
    scenes=SavedScenes();starts=json.loads((Path(__file__).parent/'tape_active_start_review_20260921.json').read_text())['episodes']
    pairs=[(e,t) for e,t in scenes.pairs['recorded'] if t>=starts[scenes.data.episodes[e]['recording']]]
    arrays=[[] for _ in range(6)]
    with torch.no_grad():
        for k in range(0,len(pairs),32):
            rgb,state,task,dt,target=scenes.batch(pairs[k:k+32]);v,sp=encode_rgb(policy,rgb)
            for store,value in zip(arrays,(v,sp.half(),state,task,dt,target)):store.append(value)
        visual,spatial,state,task,timing,target=[torch.cat(v) for v in arrays]
        features=[];resets=[];lengths=[]
        for e,ep in enumerate(scenes.data.episodes):
            stop=scenes.review['episodes'][ep['recording']]['stop_exclusive']
            vv=[]
            for k in range(0,stop,32):
                images=[]
                for row in scenes.temporal.rows[e][k:min(k+32,stop)]:
                    for role in ('global','wrist'):
                        path=scenes.root/ep['recording']/row['images'][ep['mapping'][role]]
                        image=cv2.imread(str(path))
                        if image is None:raise ValueError(str(path))
                        images.append(cv2.cvtColor(cv2.resize(image,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
                pix=torch.as_tensor(np.stack(images),device='cuda').permute(0,3,1,2).float()/127.5-1
                vv.append(policy.base.backbone.visual.net(pix).mean((-2,-1)).reshape(-1,2,policy.base.hidden))
            v=torch.cat(vv);q=ep['state'][:stop];previous=shifted_goals(q,ep['action'][:stop])
            tt=torch.tensor([r['sampled_monotonic'] for r in scenes.temporal.rows[e][:stop]],device='cuda',dtype=torch.float64)
            dt=torch.cat((tt.new_zeros(1),tt.diff())).float()[:,None]
            features.append(history_features(v[None],q[None],previous[None],dt[None])[0]);lengths.append(stop)
    full=pad_sequence(features,batch_first=True)
    epi=torch.tensor([e for e,t in pairs],device='cuda');frames=torch.tensor([t for e,t in pairs],device='cuda')
    lookup={p:k for k,p in enumerate(pairs)}
    adjacent=[(k,lookup[e,t+1]) for k,(e,t) in enumerate(pairs) if (e,t+1) in lookup]
    left,right=torch.tensor(adjacent,device='cuda').T
    startup=torch.tensor([k for k,(e,t) in enumerate(pairs) if t<starts[scenes.data.episodes[e]['recording']]+40],device='cuda')
    memory=ExecutionMemory(policy.base.hidden).cuda()
    opt=torch.optim.AdamW(memory.parameters(),lr=a.lr,weight_decay=1e-5)
    def contexts(mode='full'):
        if mode=='zero':return None
        if mode=='reset_each_frame':
            out,_=memory(full.reshape(-1,1,full.shape[-1]));return out[:,0].reshape(*full.shape[:2],-1)
        f=full
        if mode=='no_previous_command':
            f=full.clone();f[...,2*policy.base.hidden+12:2*policy.base.hidden+24]=0
        return memory(f)[0]
    def predict(ids,ctx):
        residual=None if ctx is None else ctx[epi[ids],frames[ids]]
        return policy(visual[ids],state[ids],task[ids],spatial[ids].float(),timing[ids],context_residual=residual)[0]
    @torch.no_grad()
    def evaluate(mode='full'):
        memory.eval();ctx=contexts(mode)
        pred=torch.cat([predict(slice(k,k+64),ctx) for k in range(0,len(pairs),64)])
        if not torch.isfinite(pred).all():raise RuntimeError('Nonfinite proposal')
        return dict(metrics=metrics(pred,target),progress=progression_metrics(pred,target,left,right),
            startup=metrics(pred[startup],target[startup]),
            episodes={str(e):metrics(pred[epi==e],target[epi==e]) for e in range(len(features))})
    baseline=evaluate('zero');identity=evaluate()
    if abs(baseline['metrics']['chunk_mae']-identity['metrics']['chunk_mae'])>1e-7:
        raise RuntimeError('Zero-memory identity failed')
    scope=dict(schema='tape_execution_memory_training_v1',source=str(a.checkpoint.resolve()),
        source_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),width=memory.width,visual_hidden=policy.base.hidden,
        trainable_parameters=sum(v.numel() for v in memory.parameters()),frozen='Entire original policy',
        steps=a.steps,batch_adjacent_pairs=16,windows=len(pairs),episode_lengths=lengths,lr=a.lr,
        inputs='Causal observed RGB means, measured joints, previous delivered goals minus measured joints, inter-observation interval. No frame index or elapsed-task-time input.',
        reset='Once at demonstration/episode start, never silently carried across episodes.',
        scope='Teacher-forced recorded command histories on training episodes; NOT real-world success or independent validation.',
        execution_authorized=False,robot_commands_sent=False)
    (a.output/'scope.json').write_text(json.dumps(scope,indent=2));(a.output/'baseline.json').write_text(json.dumps(baseline,indent=2))
    buckets={e:[k for k,(l,r) in enumerate(adjacent) if pairs[l][0]==e] for e in range(len(features))}
    best=float('inf');best_step=None;started=time.monotonic()
    for step in range(1,a.steps+1):
        memory.train();selected=[]
        for _ in range(16):
            e=int(rng.integers(len(features)));pool=buckets[e]
            if rng.random()<.5:
                sub=[k for k in pool if pairs[adjacent[k][0]][1]<starts[scenes.data.episodes[e]['recording']]+40]
                if sub:pool=sub
            selected.append(int(rng.choice(pool)))
        ix=torch.tensor(selected,device='cuda');ia,ib=left[ix],right[ix];ids=torch.cat((ia,ib))
        ctx=contexts();pred=predict(ids,ctx)
        seq=progression_losses(pred[:16],pred[16:],target[ia],target[ib])
        loss=precision_loss(pred,target[ids])+.5*seq['delta']+.25*seq['replan']+.1*seq['overlap']+.001*ctx.square().mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite memory loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(memory.parameters(),1.);opt.step()
        if step%a.eval_every and step!=a.steps:continue
        result=evaluate();checks={}
        for k in ('first_mae','chunk_mae','gripper_mae','right_wrist_tail'):
            checks[k]=result['metrics'][k]<=baseline['metrics'][k]*1.05+1e-6
        for e in result['episodes']:
            for k in ('first_mae','chunk_mae','gripper_mae'):
                checks[e+'/'+k]=result['episodes'][e][k]<=baseline['episodes'][e][k]*1.05+1e-6
        checks['bounds']=result['metrics']['violating_chunks']==0
        checks['startup_improves']=result['startup']['first_mae']<baseline['startup']['first_mae']*.95
        row=dict(step=step,seconds=time.monotonic()-started,loss=float(loss.detach()),metrics=result,checks=checks,eligible=all(checks.values()))
        with (a.output/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('STEP',step,'first',result['metrics']['first_mae'],'startup',result['startup']['first_mae'],'eligible',row['eligible'],flush=True)
        score=result['metrics']['chunk_mae']+result['startup']['first_mae']
        if row['eligible'] and score<best:
            best=score;best_step=step
            atomic_save(dict(schema='execution_memory_v1_NOT_DEPLOYABLE',memory={k:v.detach().cpu() for k,v in memory.state_dict().items()},
                step=step,source=scope['source'],source_sha256=scope['source_sha256'],width=memory.width,visual_hidden=policy.base.hidden,
                execution_authorized=False),a.output/'best_NOT_DEPLOYABLE.pt')
            (a.output/'best_metrics.json').write_text(json.dumps(row,indent=2))
    if best_step is not None:
        saved=torch.load(a.output/'best_NOT_DEPLOYABLE.pt',map_location='cuda',weights_only=False);memory.load_state_dict(saved['memory'])
        audit={mode:evaluate(mode) for mode in ('full','zero','reset_each_frame','no_previous_command')}
        (a.output/'memory_ablations.json').write_text(json.dumps(audit,indent=2))
    (a.output/'result.json').write_text(json.dumps(dict(steps_completed=a.steps,best_step=best_step,physical_success='NOT_EVALUATED',execution_authorized=False),indent=2))
    print('FINISHED',best_step,flush=True)


if __name__=='__main__':main()
