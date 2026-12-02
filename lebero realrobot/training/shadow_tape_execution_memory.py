"""Replay SAVED observations and historically delivered commands, no hardware.

New predictions are never fed back as measured state or claimed executed goals.
Missing intermediate saved RGB means this is not exact live-stream recreation.
"""
import argparse,hashlib,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import cv2
from tape_candidate_trial_adapter import CandidateTrialPolicy
from tape_execution_memory import ExecutionMemory,history_features
from diagnose_stalled_tape_policy import live_buffer
from diagnose_failed_two_step import inputs,image
from so101_wam import normalize,denormalize

ROOT=Path(__file__).resolve().parents[1]
JOINTS=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','memory','run','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frames',nargs='+',type=int,default=[20,40,100,300,500,700])
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(6);cv2.setNumThreads(1)
    pack=torch.load(a.memory,map_location='cpu',weights_only=False)
    if pack['schema']!='execution_memory_v1_NOT_DEPLOYABLE' or pack['execution_authorized'] is not False:
        raise ValueError('Only offline memory candidates accepted')
    if hashlib.sha256(a.base.read_bytes()).hexdigest()!=pack['source_sha256']:
        raise ValueError('Memory base policy digest mismatch')
    candidate=CandidateTrialPolicy(a.base,ROOT/'training/local_runtime/temporal_multiview_shadow_bundle_v1.pt',ROOT/'training/local_runtime/tape_full_precision_step1000.pt')
    engine=candidate.engine
    memory=ExecutionMemory(pack['visual_hidden'],pack['width']).eval();memory.load_state_dict(pack['memory'])
    events=[json.loads(s) for s in (a.run/'control.jsonl').read_text().splitlines()]
    attempts={(r['frame'],r['side']):r for r in events if r['event']=='command_attempt'}
    sent={side:[] for side in ('left','right')}
    for r in events:
        if r['event']=='command_transmitted':
            attempt=attempts[r['frame'],r['side']]
            sent[r['side']].append((r['write_completed_monotonic'],[attempt['goal'][j] for j in JOINTS]))
    for side in sent:sent[side].sort(key=lambda x:x[0])
    arm=next(r for r in events if r['event']=='armed_seeded_pose_only')
    obs=[r for r in events if r['event']=='observation' and r['host_sample_monotonic']>=arm['logged_monotonic']]
    hidden=None;prev_time=None;results=[];latest_x=None;first_features=None
    with torch.inference_mode():
        for r in obs:
            if r['frame']>max(a.frames):break
            stamp=r['host_sample_monotonic'];q=np.array(r['native_state'],dtype=np.float32)
            goal=list(arm['pose'])
            for si,side in enumerate(('left','right')):
                eligible=[x for x in sent[side] if x[0]<=stamp]
                if eligible:goal[6*si:6*si+6]=eligible[-1][1]
            packets=[(role,dict(sequence=r['camera'][role]['sequence'],time=r['camera'][role]['received_monotonic'],
                payload=image(a.run/role/f"{r['frame']:06d}.png"))) for role in ('global','wrist')]
            engine.prepare_packets(packets)
            vv=torch.stack([engine._feature_cache[(role,c['sequence'],c['time'])][0] for role,c in packets])[None,None]
            qq=normalize(torch.tensor(q))[None,None];gg=normalize(torch.tensor(goal,dtype=torch.float32))[None,None]
            dt=torch.tensor([[[0. if prev_time is None else stamp-prev_time]]],dtype=torch.float32)
            f=history_features(vv,qq,gg,dt);residual,hidden=memory(f,hidden);prev_time=stamp
            if first_features is None:first_features=f.clone()
            if r['frame'] not in a.frames:continue
            try:x=inputs(engine,live_buffer(events,a.run,r['frame']),stamp)
            except ValueError as exc:
                results.append(dict(frame=r['frame'],skipped=str(exc)));continue
            v,sp,s,timing,actual=x;task=torch.ones(1,dtype=torch.long)
            base,_=engine.model(v,s,task,sp,timing)
            pred,_=engine.model(v,s,task,sp,timing,context_residual=residual[:,0])
            reset,_=memory(f,None)
            reset_pred,_=engine.model(v,s,task,sp,timing,context_residual=reset[:,0])
            native=denormalize(pred)[0].numpy();plain=denormalize(base)[0].numpy()
            row=dict(frame=r['frame'],measured=actual.tolist(),previous_delivered_goal=goal,
                base_first_delta=(plain[0]-actual).tolist(),memory_first_delta=(native[0]-actual).tolist(),
                memory_action_chunk=native.tolist(),context_norm=float(residual.norm()),
                reset_memory_first_delta=(denormalize(reset_pred)[0,0].numpy()-actual).tolist())
            results.append(row);latest_x=(x,f,hidden)
            print('FRAME',r['frame'],'left elbow',row['base_first_delta'][2],'->',row['memory_first_delta'][2],flush=True)
        if latest_x is None:raise RuntimeError('No valid saved windows')
        x,f,h=latest_x;v,sp,s,timing,actual=x;times=[]
        for i in range(25):
            start=time.perf_counter();ctx,_=memory(f,h)
            engine.model(v,s,torch.ones(1,dtype=torch.long),sp,timing,context_residual=ctx[:,0])
            if i>=5:times.append((time.perf_counter()-start)*1000)
    report=dict(memory_step=pack['step'],base=str(a.base),memory=str(a.memory),results=results,
        latency_ms=dict(median=float(np.median(times)),p95=float(np.quantile(times,.95))),
        latency_scope='Cached image features, one memory update and full policy; excludes cameras/CNN encoding/serial writes.',
        history_scope='Replay of actual saved states and historical SDK-transmitted goals, NOT self-generated closed-loop execution.',
        missing_intermediate_RGB=True,robot_commands_sent=False,execution_authorized=False)
    a.output.write_text(json.dumps(report,indent=2));print('SAVED',a.output,flush=True)


if __name__=='__main__':main()
