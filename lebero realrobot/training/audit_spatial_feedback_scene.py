"""Saved-scene action range audit; never reads cameras/serial or executes actions."""
import argparse
import json
from pathlib import Path
import torch
from infer_tape_temporal import TimestampedTapeInference
from spatial_future_feedback import LocalVelocityFutureFeedback,ActionResidualFutureFeedback,DistinctFutureFeedback,ContextualFutureFeedback,SceneContextFutureFeedback
from cache_timestamped_shadow import tensor_digest
from audit_temporal_shadow import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','adapter','scene','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--base',type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(2)
    parent=TimestampedTapeInference(a.parent,device='cpu',base_override=a.base).model.eval()
    pack=torch.load(a.adapter,map_location='cpu',weights_only=False)
    if tensor_digest(parent.state_dict())!=pack['parent_digest']:raise ValueError('Different parent')
    cls={'local_velocity':LocalVelocityFutureFeedback,'action_residual':ActionResidualFutureFeedback,
         'distinct_future':DistinctFutureFeedback,'contextual_future':ContextualFutureFeedback,
         'scene_context_future':SceneContextFutureFeedback}[pack['architecture']]
    model=cls(parent,channels=pack['channels'],rank=pack['rank'],feedback_rank=pack['feedback_rank']).eval()
    if set(model.adapter_state())!=set(pack['adapter']):raise ValueError('Adapter schema mismatch')
    model.load_state_dict(pack['adapter'],strict=False)
    scene=torch.load(a.scene,map_location='cpu',weights_only=False)
    if scene['schema']!='timestamped_unlabelled_shadow_v1' or scene['has_action_labels'] is not False:raise ValueError('Unexpected scene type')
    if scene['backbone_digest']!=tensor_digest(parent.base.backbone.state_dict()):raise ValueError('Different encoder')
    predictions={k:[] for k in ('off','on','zero','shuffled')}
    with torch.inference_mode():
        for start in range(0,len(scene['state']),32):
            v,s,sp,dt=[scene[k][start:start+32].float() for k in ('visual','state','spatial','timing')]
            t=torch.ones(len(s),dtype=torch.long)
            for mode in predictions:predictions[mode].append(model(v,s,t,sp,dt,feedback=mode)[0])
    predictions={k:torch.cat(v) for k,v in predictions.items()}
    if not torch.equal(predictions['off'],predictions['zero']):raise RuntimeError('Zero parity failed')
    result=dict(scene=str(a.scene),adapter=str(a.adapter),step=pack['step'],
        scope='Previously captured unlabelled observations, NOT live and NOT a task success/accuracy test',
        execution_authorized=False,metrics={k:metrics(v,scene['state']) for k,v in predictions.items()})
    scale=predictions['on'].new_tensor([100]*5+[50]+[100]*5+[50])
    change=(predictions['on']-predictions['off']).abs()*scale
    result['action_change_native']=dict(mean=float(change.mean()),maximum=float(change.max()))
    a.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(output=str(a.output),action_change=result['action_change_native'],
        parent_overshoot=result['metrics']['off']['max_overshoot_native'],
        candidate_overshoot=result['metrics']['on']['max_overshoot_native'])),flush=True)


if __name__=='__main__':main()
