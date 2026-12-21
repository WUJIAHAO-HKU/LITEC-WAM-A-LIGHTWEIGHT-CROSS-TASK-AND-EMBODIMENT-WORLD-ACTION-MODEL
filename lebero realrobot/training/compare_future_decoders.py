"""Before/after renderer comparison with exactly the SAME predicted future latent."""
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from audit_future_components import pixels,sheet
from infer_tape_temporal import TimestampedTapeInference
from multitask_wam import ViewDecoder
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('adapter','cache','spatial','data-root','old-renderer','new-renderer','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--frame',type=int,default=140)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.3)
    model=TimestampedTapeInference(a.adapter,device='cuda').model.eval()
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root)
    pair=(3,a.frame)
    v,s,task,actions,future,q,sp,dt=temporal.batch([pair],'recorded')
    predicted_actions,out=model(v,s,task,sp,dt)
    forecast=model.base.world(v,s,task,predicted_actions,out['context'])['future']
    preds=[];recons=[]
    for path in (a.old_renderer,a.new_renderer):
        saved=torch.load(path,map_location='cpu',weights_only=False)
        renderer=ViewDecoder(saved['hidden']).cuda().eval();renderer.load_state_dict(saved['model'])
        preds.append(pixels(renderer.dual(forecast)[0]))
        recons.append(pixels(renderer.dual(future)[0]))
    truth=data.episodes[3]['pixels'][a.frame+1:a.frame+data.h+1].clone()
    sheet([truth,*preds],a.output/'grasp_prediction_before_after.png',
        'LiteC-WAM | Same predicted future, improved decoder',
        row_labels=('Real future RGB','Prediction / old decoder','Prediction / updated decoder'),
        footer='Both prediction rows use identical model-predicted future latents; neither receives real future images.')
    sheet([truth,*recons],a.output/'oracle_reconstruction_before_after.png',
        'Diagnostic oracle | True-future reconstruction',
        row_labels=('Real future RGB','Real latent / old decoder','Real latent / updated decoder'),
        footer='Diagnostic only: these reconstructions use real future latents. They are NOT model future predictions.')
    for k in range(data.h):
        for view,name in enumerate(('global','right_wrist')):
            Image.fromarray(preds[1][k,view].permute(1,2,0).numpy()).save(a.output/f'{name}_predicted_{k+1:02d}.png')
    torch.save(dict(predicted_latent=forecast.cpu(),true_future_latent=future.cpu(),
        predicted_actions=predicted_actions.cpu(),old_prediction=preds[0],new_prediction=preds[1],truth=truth),a.output/'raw.pt')
    report=dict(recording=data.episodes[3]['recording'],anchor_frame=a.frame,
        anchor_selection='Frame in visually inspected approach/grasp segment, chosen before predicted images were rendered',
        source_policy=str(a.adapter),old_renderer=str(a.old_renderer),new_renderer=str(a.new_renderer),
        identical_predicted_latents=True,policy_changed=False,robot_commands_sent=False,
        scope='Fitted-demonstration reconstruction and forecast diagnostic; not a rollout success measurement')
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
