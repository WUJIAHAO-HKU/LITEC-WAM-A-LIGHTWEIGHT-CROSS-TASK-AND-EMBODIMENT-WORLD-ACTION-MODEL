"""Generate explicitly synthetic RGB/action branches from TRAIN anchors only.

No pseudo-success labels. A three-teacher disagreement filter and development
calibration reject unreliable branches. Generated pixels are re-encoded before
feeding subsequent policy steps, so pixel/latent deployment paths agree.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from multitask_data import RealDataset
from multitask_wam import ViewDecoder
from train_multitask import load_policy
from train_so101_wam import atomic_save


@torch.no_grad()
def render_and_encode(renderer,encoder,features):
    b,h=features.shape[:2]
    flattened=features.reshape(-1,features.shape[-1])
    views=torch.arange(2,device=features.device).repeat(b*h)
    pixels=[]; encoded=[]
    for start in range(0,len(flattened),32):
        rgb=renderer(flattened[start:start+32],views[start:start+32])
        # Match stored 8-bit RGB, including quantization, rather than training
        # the student with privileged pre-decoder future latents.
        quantized=((rgb.clamp(-1,1)+1)*127.5).round().to(torch.uint8)
        encoded.append(encoder(F.interpolate(quantized.float()/127.5-1,size=(64,64),mode='area')))
        pixels.append(quantized.cpu())
    return torch.cat(encoded).reshape_as(features),torch.cat(pixels).reshape(b,h,2,3,128,128)


@torch.no_grad()
def calibration(models,renderer,data):
    result={}
    for task,ep in enumerate(data.episodes):
        disagreements=[]; state_disagreements=[]; roundtrip=[]; nearest=[]; errors=[]; still=[]
        reference=ep['visual'][ep['frame_split'].to(data.device)==0].flatten(1)
        pairs=data.pairs('dev',task)
        for start in range(0,len(pairs),8):
            v,s,t,a,f,q=data.batch(pairs[start:start+8])
            predictions=[m.world(v,s,t,a) for m in models]
            stacked=torch.stack([x['future'] for x in predictions])
            mean=stacked.mean(0)
            disagreements.append(stacked.var(0,unbiased=False).mean((1,2,3)))
            qs=torch.stack([x['next_state'] for x in predictions])
            state_disagreements.append(qs.var(0,unbiased=False).mean((1,2)))
            errors.append((mean-f).square().mean((1,2,3)))
            still.append((v[:,-1,None]-f).square().mean((1,2,3)))
            rt,_=render_and_encode(renderer,models[0].backbone.visual,f)
            roundtrip.append((rt-f).square().mean((1,2,3)))
            distance=torch.cdist(rt.flatten(0,1).flatten(1),reference).square()/reference.shape[-1]
            nearest.append(distance.min(1).values)
        def threshold(values): return float(torch.quantile(torch.cat(values),.95)*2+1e-7)
        mse=float(torch.cat(errors).mean()); persistence=float(torch.cat(still).mean())
        result[ep['task']]={'world_mse':mse,'persistence_mse':persistence,
                           'world_beats_persistence':mse<persistence,
                           'disagreement_max':threshold(disagreements),
                           'state_disagreement_max':threshold(state_disagreements),
                           'roundtrip_mse_max':threshold(roundtrip),
                           'nearest_train_mse_max':threshold(nearest),
                           'calibration_split':'dev only; test not consulted'}
    return result


def save_preview(path,pixels,fps):
    # A contact sheet/video of model outputs, never substituted for real evidence.
    import imageio_ffmpeg
    import subprocess
    b,h,v,c,height,width=pixels.shape
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-n','-f','rawvideo',
         '-pix_fmt','rgb24','-s',f'{width*2}x{height+24}','-r',str(fps),'-i','pipe:0',
         '-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    for pair in pixels[0]:
        frame=np.concatenate([pair[0].permute(1,2,0).numpy(),pair[1].permute(1,2,0).numpy()],axis=1)
        strip=np.full((24,width*2,3),255,dtype=np.uint8)
        cv2.putText(strip,'MODEL GENERATED - NOT REAL',(3,16),cv2.FONT_HERSHEY_SIMPLEX,.37,(25,25,25),1,cv2.LINE_AA)
        process.stdin.write(np.concatenate([strip,frame],0).tobytes())
    process.stdin.close()
    errors=process.stderr.read().decode(errors='replace')
    if process.wait(): raise RuntimeError(errors)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--attempts',type=int,default=24)
    p.add_argument('--max-chunks',type=int,default=3)
    p.add_argument('--start-only',action='store_true',help='Long-horizon diagnostic from the earliest eligible task start')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3); torch.manual_seed(73)
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True
    data=RealDataset(args.run/'real_cache.pt')
    models=[load_policy(args.run/f'teacher_s{seed}'/'best.pt')[0].eval() for seed in range(3)]
    saved=torch.load(args.run/'renderer'/'best.pt',map_location='cpu',weights_only=False)
    renderer=ViewDecoder(saved['hidden']).cuda().eval(); renderer.load_state_dict(saved['model'])
    filters=calibration(models,renderer,data)
    (args.output/'calibration.json').write_text(json.dumps(filters,indent=2))
    print('CALIBRATION '+json.dumps(filters),flush=True)
    rows=[]; branches=[]; rejected=Counter(); previews=Counter(); rng=np.random.default_rng(73)
    for episode_id,ep in enumerate(data.episodes):
        settings=filters[ep['task']]
        if not settings['world_beats_persistence']:
            rejected[ep['task']+'/world_not_better_than_persistence']+=args.attempts
            print('TASK_REJECTED '+ep['task']+' world forecast has not passed development baseline',flush=True)
            continue
        reference=ep['visual'][ep['frame_split'].to(data.device)==0].flatten(1)
        anchors=([ep['splits']['train'][0]] if args.start_only else
                 rng.choice(ep['splits']['train'],size=args.attempts,replace=len(ep['splits']['train'])<args.attempts))
        for attempt,source_frame in enumerate(anchors):
            v,s,t,*_=data.batch([(episode_id,int(source_frame))])
            initial_v=v[0].cpu(); initial_s=s[0].cpu()
            future_visual=[]; future_states=[]; future_actions=[]; future_pixels=[]; quality=[]
            stopped=None
            for chunk in range(args.max_chunks):
                out=models[0](v,s,t)
                proposed=models[0].flow_prediction(out)
                # Smooth sub-unit perturbations, not arbitrary out-of-distribution motion.
                noise=torch.randn(1,2,12,device='cuda')*.002
                smooth=F.interpolate(noise.transpose(1,2),size=data.h,mode='linear',align_corners=True).transpose(1,2)
                action=(proposed+smooth).clamp(-1,1)
                predictions=[m.world(v,s,t,action) for m in models]
                futures=torch.stack([x['future'] for x in predictions])
                states=torch.stack([x['next_state'] for x in predictions])
                feature=futures.mean(0); next_state=states.mean(0)
                disagreement=float(futures.var(0,unbiased=False).mean())
                state_disagreement=float(states.var(0,unbiased=False).mean())
                if disagreement>settings['disagreement_max']:
                    stopped='world_disagreement'; break
                if state_disagreement>settings['state_disagreement_max']:
                    stopped='state_disagreement'; break
                if next_state.abs().max()>1.03 or not torch.isfinite(feature).all():
                    stopped='state_bounds_or_nonfinite'; break
                encoded,pixels=render_and_encode(renderer,models[0].backbone.visual,feature)
                cycle=float((encoded-feature).square().mean())
                distance=float((torch.cdist(encoded.flatten(0,1).flatten(1),reference).square()/reference.shape[-1]).min(1).values.max())
                if cycle>settings['roundtrip_mse_max']:
                    stopped='renderer_inconsistency'; break
                if distance>settings['nearest_train_mse_max']:
                    stopped='outside_visual_support'; break
                next_state=next_state.clamp(-1,1)
                future_visual.append(encoded[0].cpu()); future_states.append(next_state[0].cpu())
                future_actions.append(action[0].cpu()); future_pixels.append(pixels)
                quality.append({'chunk':chunk,'world_disagreement':disagreement,'state_disagreement':state_disagreement,
                                'renderer_roundtrip_mse':cycle,'nearest_train_mse':distance})
                v=torch.cat([v,encoded],1)[:,-data.c:]
                s=torch.cat([s,next_state],1)[:,-data.c:]
            if stopped: rejected[ep['task']+'/'+stopped]+=1
            if not future_visual: continue
            visual=torch.cat([initial_v,*future_visual]); state=torch.cat([initial_s,*future_states])
            actions=torch.cat([torch.zeros(data.c-1,12),*future_actions])
            pixels=torch.cat(future_pixels,1)
            branch_id=len(branches)
            branch={'id':branch_id,'task':ep['task'],'task_id':episode_id,'source_episode':episode_id,
                    'source_frame':int(source_frame),'generated_steps':len(actions)-data.c+1,
                    'accepted_chunks':len(future_visual),'termination':stopped or 'requested_horizon',
                    'quality':quality,'success_label':None,'synthetic':True,'anchor_split':'train'}
            atomic_save({'metadata':branch,'generated_rgb':pixels[0],'visual':visual,'state':state,
                         'action':actions[data.c-1:]},args.output/f'branch_{branch_id:04d}.pt')
            # Require at least one generated observation in the policy context;
            # merely relabeling an unchanged real context is not imagined-state training.
            for index in range(data.c,len(visual)-data.h):
                rows.append({'source_episode':episode_id,'source_frame':int(source_frame),'branch_id':branch_id,
                    'visual':visual[index-data.c+1:index+1],'state':state[index-data.c+1:index+1],
                    'task':torch.tensor(episode_id),'action':actions[index:index+data.h],
                    'future':visual[index+1:index+data.h+1],'next_state':state[index+1:index+data.h+1]})
            if previews[ep['task']]<2:
                fps=1/float(torch.median(torch.diff(ep['time'])))
                save_preview(args.output/f'{ep["task"]}_synthetic_{previews[ep["task"]]}.mp4',pixels,fps)
                previews[ep['task']]+=1
            branches.append(branch)
            print('BRANCH '+json.dumps({k:v for k,v in branch.items() if k!='quality'}),flush=True)
    atomic_save({'schema':'litec-wam.synthetic-training.v1','split':'train','rows':rows,'branches':branches,
                 'teacher_checkpoints':[str(args.run/f'teacher_s{s}'/'best.pt') for s in range(3)],
                 'success_labels_provided':False,'generated_samples_are_independent_trials':False},args.output/'synthetic.pt')
    report={'attempted_branches':args.attempts*len(data.episodes),'accepted_branches':len(branches),
            'training_windows':len(rows),'accepted_by_task':dict(Counter(x['task'] for x in branches)),
            'stop_or_rejection_reasons':dict(rejected),'calibration':filters,
            'real_world_validated':False,'success_rate':None,'test_data_used':False}
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE '+json.dumps(report),flush=True)


if __name__=='__main__': main()
