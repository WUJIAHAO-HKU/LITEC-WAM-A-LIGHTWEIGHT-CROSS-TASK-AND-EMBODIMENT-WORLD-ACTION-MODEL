"""Offline component-swap diagnosis. Does not save/deploy hybrid weights."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_tape_spatial import SpatialData,evaluate
from infer_tape_wam import TapeInPolicy


def main():
    root=Path(__file__).resolve().parent
    output=root/'tape_camera_shift_20260919_v1/component_swap_diagnosis.json'
    if output.exists():raise FileExistsError(output)
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.35)
    parent=root/'tape_scene_feasible_20260919_v1/best.pt'
    new=root/'tape_camera_shift_20260919_v1/best.pt'
    policy=TapeInPolicy(parent)
    original=policy.saved['model']
    changed=torch.load(new,map_location='cpu',weights_only=False)['model']
    for key,value in original.items():
        if key.startswith('backbone.') and not torch.equal(value,changed[key]):
            raise ValueError('Shared core changed; swap experiment invalid')
    data=SpatialData(root/'tape_in_three_episodes_20260919_v1/real_cache.pt',root/'tape_spatial_maps_20260919.pt')
    trial=root.parent/'data/tape_model_closedloop_qualification_20260919_c'
    observations={r['frame']:r for r in [json.loads(s) for s in (trial/'control.jsonl').read_text().splitlines()] if r['event']=='observation'}
    samples=[]
    for frame in (9,15):
        ids=range(frame-4,frame+1)
        views=[]
        for role in ('global','wrist'):
            images=[]
            for i in ids:
                bgr=cv2.imread(str(trial/role/f'{i:06d}.png'))
                if bgr is None:raise ValueError('Missing observed image')
                images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
            views.append(images)
        samples.append((frame,views,[observations[i]['native_state'] for i in ids]))
    results=[]
    for name,use_new_spatial,use_new_other in [('parent',False,False),('new_spatial_only',True,False),
                                               ('new_other_only',False,True),('new_all',True,True)]:
        mixed={key:(changed[key] if (use_new_spatial if key.startswith('spatial_observation_adapter.') else use_new_other) else value)
               for key,value in original.items()}
        policy.model.load_state_dict(mixed,strict=True);policy.model.eval()
        metrics=evaluate(policy.model,data)
        live=[]
        for frame,views,states in samples:
            try:
                prediction=policy.predict(*views,states)
                live.append({'frame':frame,'first_delta':(prediction['actions'][0]-np.asarray(states[-1])).tolist(),
                             'domain_correction':prediction['domain_correction_max_native']})
            except ValueError as exc:live.append({'frame':frame,'rejected':str(exc)})
        row={'condition':name,'full_untrimmed_demonstration_metrics':metrics,'recorded_trial_predictions':live}
        results.append(row)
        print(json.dumps({'condition':name,'clean_first_mae':[round(x['first_mae'],4) for x in metrics.values()],
            'recorded_right_grip_delta':[round(x['first_delta'][11],4) if 'first_delta' in x else x['rejected'] for x in live]}),flush=True)
    output.write_text(json.dumps({'scope':'Offline component swap, not deployed or autonomous success',
        'full_untrimmed_demonstrations':True,'motor_commands_sent':False,'hybrid_weights_saved':False,
        'parent':str(parent),'augmented':str(new),'results':results},indent=2))


if __name__=='__main__':main()
