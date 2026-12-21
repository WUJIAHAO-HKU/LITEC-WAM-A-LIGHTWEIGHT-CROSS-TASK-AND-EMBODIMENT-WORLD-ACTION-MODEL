"""Batch-1 synchronized wall latency; real saved RGB in RAM, no robot I/O."""
import argparse,json,platform,time
from pathlib import Path
import cv2
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from command_future_refeedback import refine_proposal
from learned_command_feedback import LearnedCommandFeedback,predict_with_learned_feedback
from cache_timestamped_shadow import tensor_digest

def main():
    p=argparse.ArgumentParser()
    for n in ('checkpoint','input','rgb','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--base',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=6)
    p.add_argument('--learned-adapter',type=Path)
    p.add_argument('--repeats',type=int,default=100);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    model=TimestampedTapeInference(a.checkpoint,device=a.device,base_override=a.base).model.eval().requires_grad_(False)
    pack=torch.load(a.input,map_location='cpu',weights_only=False)
    if tensor_digest(model.state_dict())!=pack['parent_digest']:raise ValueError('Benchmark model differs from effect audit')
    adapter=None
    if a.learned_adapter:
        saved=torch.load(a.learned_adapter,map_location='cpu',weights_only=False)
        if saved['schema']!='learned_command_feedback_v1_NOT_DEPLOYABLE' or saved['execution_authorized'] is not False:
            raise ValueError('Expected offline learned feedback adapter')
        if saved['parent_digest']!=pack['parent_digest']:raise ValueError('Adapter parent differs from timing benchmark')
        adapter=LearnedCommandFeedback(**saved['config']).to(a.device).eval()
        adapter.load_state_dict(saved['adapter'])
    args=tuple(x.to(a.device) for x in pack['inputs']);rgb=torch.load(a.rgb,map_location='cpu',weights_only=False)['rgb']
    def sync():
        if a.device.startswith('cuda'):torch.cuda.synchronize()
    def encode():
        x=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in rgb])
        x=torch.as_tensor(x,device=a.device).permute(0,3,1,2).float()/127.5-1
        grid=model.base.backbone.visual.net(x);mean=grid.mean((-2,-1))
        return mean.reshape(1,5,2,-1),(grid-mean[...,None,None]).half().float().reshape(1,5,2,-1,4,4)
    def run(name,raw):
        v,s,t,sp,dt=args
        if raw:v,sp=encode()
        if name.startswith('baseline'):
            actions,out=model(v,s,t,sp,dt)
            if name.endswith('paired'):model.base.world(v,s,t,actions,out['context'])
        elif name.startswith('learned'):
            actions,_=predict_with_learned_feedback(model,adapter,v,s,t,sp,dt,paired_forecast=name.endswith('paired'))
        else:
            actions,_=refine_proposal(model,v,s,t,sp,dt,paired_forecast=name.endswith('paired'))
        # Include synchronization and final action transfer to host.
        return actions.cpu().numpy()
    results={};names=['baseline_action','refeed_action','baseline_paired','refeed_paired'];rng=np.random.default_rng(2191)
    if adapter is not None:names=['baseline_action','learned_action','baseline_paired','learned_paired']
    with torch.inference_mode():
        parity=float((model(*args)[0].cpu()-pack['baseline']).abs().max())
        if parity>1e-5:raise RuntimeError('CPU/GPU baseline parity failed: '+str(parity))
        for raw in (False,True):
            for name in names:
                for _ in range(10):run(name,raw)
            times={n:[] for n in names}
            for i in range(a.repeats):
                for name in rng.permutation(names):
                    sync();start=time.perf_counter();run(name,raw);sync()
                    times[name].append((time.perf_counter()-start)*1000)
            results['rgb_resize_encoder_policy' if raw else 'cached_features_policy']={n:dict(n=len(v),median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),min_ms=float(np.min(v)),max_ms=float(np.max(v))) for n,v in times.items()}
            print(json.dumps({('rgb' if raw else 'features'):results['rgb_resize_encoder_policy' if raw else 'cached_features_policy']}),flush=True)
    report=dict(device=a.device,device_name=torch.cuda.get_device_name() if a.device.startswith('cuda') else platform.processor(),
        host=platform.node(),threads=a.threads,batch=1,warmup_each=10,results=results,baseline_max_normalized_error_vs_gpu=parity,
        same_weights_verified=True,robot_commands_sent=False,
        scope='Real saved image buffers. RGB path includes 10-image resize, host-to-device transfer, frozen CNN, policy and output-to-host. Excludes USB/camera acquisition, JPEG disk I/O, guards, serial writes and mechanical motion.',
        model_work='baseline: 1 policy pass. refeed: add 1 world pass and 1 flow-head pass. paired: add final-action world recomputation.',
        nominal_control_period_ms=94,learned_adapter=str(a.learned_adapter) if a.learned_adapter else None)
    a.output.write_text(json.dumps(report,indent=2))
    print('COMPLETE',str(a.output),flush=True)

if __name__=='__main__':main()
