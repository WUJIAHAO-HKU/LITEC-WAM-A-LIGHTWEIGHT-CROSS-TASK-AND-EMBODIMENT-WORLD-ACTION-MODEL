"""Same-weight world-feedback intervention on archived RGB. No robot imports."""
import argparse
import json
import time
from pathlib import Path
import cv2
import torch
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import encode_rgb
from tape_critical_stages import stage_masks, stage_metrics, SCALE
from tape_prefix_focus import multistep_tail_metrics
from validate_command_future_feedback import metrics


@torch.no_grad()
def without_feedback(model, out):
    condition = model.base.feedback_norm(out['context'])
    changed = {**out, 'condition': condition,
        'anchor': model.base.bound_action(out['current']+model.base.anchor(condition).reshape(-1,8,12))}
    return model.base.flow_prediction(changed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phases',type=Path,default=Path(__file__).with_name('tape_critical_phases_20260922.json'))
    p.add_argument('--history-profile',default='recorded',choices=('recorded','dev_6p5_9','dev_9_7p5_drop'))
    a=p.parse_args();a.output.mkdir(exist_ok=False)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    model,pack=load_candidate(a.checkpoint,'cuda');scenes=SavedScenes()
    starts=json.loads(Path('tape_active_start_review_20260921.json').read_text())['episodes']
    pairs=[(e,t) for e,t in scenes.pairs[a.history_profile] if t>=starts[scenes.data.episodes[e]['recording']]]
    values={'feedback_on':[],'feedback_off':[]};targets=[];states=[];times=[]
    with torch.inference_mode():
        for start in range(0,len(pairs),32):
            rgb,s,task,dt,y=scenes.batch(pairs[start:start+32],profile=a.history_profile);v,sp=encode_rgb(model,rgb)
            on,out=model(v,s,task,sp,dt);off=without_feedback(model,out)
            values['feedback_on'].append(on);values['feedback_off'].append(off)
            targets.append(y);states.append(s[:,-1])
            if start==0:
                torch.save(dict(inputs=[x[:1].cpu() for x in (v,s,task,sp,dt)],
                    checkpoint=str(a.checkpoint),scope='Archived input; excludes camera/USB/actuator latency'),a.output/'latency_fixture.pt')
        target=torch.cat(targets);state=torch.cat(states)
        masks=stage_masks(pairs,scenes.data.episodes,json.loads(a.phases.read_text()),target)
        result=dict(checkpoint=str(a.checkpoint),step=pack['step'],robot_commands_sent=False,
            history_profile=a.history_profile,window_pairs=pairs,
            scope='Same weights; identical real RGB/state/timing. Training-demo fit, NOT closed-loop success. No true future input.',
            phase_scope=json.loads(a.phases.read_text())['scope'],variants={})
        for name,parts in values.items():
            pred=torch.cat(parts)
            result['variants'][name]=dict(all=metrics(pred,target),tail=multistep_tail_metrics(pred,target),
                stages=stage_metrics(pred,target,masks))
            result['variants'][name]['per_episode_stages']={}
            for e,ep in enumerate(scenes.data.episodes):
                emask=torch.tensor([i==e for i,t in pairs],device=target.device)
                result['variants'][name]['per_episode_stages'][ep['recording']]=stage_metrics(
                    pred,target,{k:mask & emask for k,mask in masks.items()})
        on,off=(torch.cat(values[n]) for n in ('feedback_on','feedback_off'))
        scale=on.new_tensor(SCALE);error=(on-target).abs()*scale
        result['feedback_changes_action_mae']=float(((on-off).abs()*scale).mean())
        result['worst_coordinates']=[]
        for flat in error.flatten().topk(20).indices.tolist():
            w,rem=divmod(flat,96);h,j=divmod(rem,12);e,t=pairs[w]
            ep=scenes.data.episodes[e]
            offset=50 if j in (5,11) else 0
            future_actual=ep['state'][t+h+1,j]*scale[j]+offset
            result['worst_coordinates'].append(dict(episode=ep['recording'],frame=t,
                target_frame=t+h,action_step=h+1,joint=j,error=float(error[w,h,j]),
                prediction=float(on[w,h,j]*scale[j]+offset),target=float(target[w,h,j]*scale[j]+offset),
                measured_before=float(state[w,j]*scale[j]+offset),measured_next_to_target=float(future_actual),
                measured_scope='Recorded response to HUMAN goals, not this counterfactual prediction'))
    with (a.output/'report.json').open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({n:r['all'] for n,r in result['variants'].items()}),flush=True)
    print('WORST',result['worst_coordinates'][:3],flush=True)


if __name__=='__main__':main()
