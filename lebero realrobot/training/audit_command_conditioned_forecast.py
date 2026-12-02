"""Check actual frozen world implementation on recorded action prefixes."""
import json
from pathlib import Path
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools,get_batch
from command_conditioned_forecast import forecast_command_prefix
from so101_wam import denormalize

def main():
    root=Path(__file__).resolve().parent;out=root/'wrist_execution_20260921_v1/command_world_audit.json'
    cfg=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments'];resolve=lambda x:(root/x).resolve()
    torch.set_num_threads(2)
    model=TimestampedTapeInference(resolve(cfg['parent']),device='cuda').model.eval().requires_grad_(False)
    data=SpatialData(resolve(cfg['cache']),resolve(cfg['spatial']));temporal=TemporalData(data,resolve(cfg['data_root']));pools=make_pools(data,temporal)
    pairs=pools['recorded']['dev'];metrics={n:[] for n in ('internal_seed','emitted_prediction','recorded_command')};prefixdiff=0.
    with torch.inference_mode():
        for start in range(0,len(pairs),32):
            v,s,t,a,f,q,sp,dt=get_batch(data,temporal,pairs[start:start+32],'recorded')
            pred,context=model(v,s,t,sp,dt)
            native=denormalize(a)
            full=forecast_command_prefix(model,v,s,t,context['context'],native)['forecast']
            prefix=forecast_command_prefix(model,v,s,t,context['context'],native[:,:1])['forecast']
            for k in ('future','next_state'):
                diff=float((full[k][:,0]-prefix[k][:,0]).abs().max());prefixdiff=max(prefixdiff,diff)
            emitted=model.base.world(v,s,t,pred,context['context'])
            for name,forecast in [('internal_seed',context),('emitted_prediction',emitted),('recorded_command',full)]:
                err=(denormalize(forecast['next_state'])-denormalize(q)).abs()
                ve=(forecast['future']-f).square().mean((2,3))
                metrics[name].append(torch.stack((err[:,0].mean(1),err.mean((1,2)),ve[:,0]),1).cpu())
    if prefixdiff>1e-5:raise RuntimeError('World violates first-step action-prefix independence')
    result=dict(windows=len(pairs),metrics={n:dict(zip(('first_state_mae','chunk_state_mae','first_visual_latent_mse'),torch.cat(rows).mean(0).tolist())) for n,rows in metrics.items()},
        first_step_unknown_suffix_max_difference=prefixdiff,scope='Recorded-demo development diagnostic. Only recorded_command corresponds to commands that generated ground-truth future; other paths are counterfactual, not rollout errors.',
        interface_changes_actions=False,labels_shifted=False,robot_commands_sent=False,execution_authorized=False)
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
