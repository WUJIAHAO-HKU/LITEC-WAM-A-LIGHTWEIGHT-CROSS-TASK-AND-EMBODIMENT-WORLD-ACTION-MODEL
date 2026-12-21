"""Separate decoder reconstruction error from causal future-prediction error."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from infer_tape_temporal import TimestampedTapeInference
from multitask_wam import ViewDecoder
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData


def pixels(x):
    return ((x.clamp(-1,1)+1)*127.5).round().byte().cpu()


def sheet(rows,path,title,row_labels=None,footer=None):
    steps=[0,2,4,7];tile=192;left=225;top=90
    im=Image.new('RGB',(left+4*(tile+14)+20,top+6*(tile+35)+80),'white')
    d=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
    d.text((20,15),title,font=bold,fill='#17324c')
    d.text((20,46),'Fixed recorded grasp/transfer context; 128px native images; no image enhancement.',font=font,fill='#4f6478')
    for v,view in enumerate(('Global camera','Right wrist camera')):
        for method,label in enumerate(row_labels or ('Real future RGB','Decode real future latent','Decode predicted future latent')):
            y=top+(v*3+method)*(tile+35)
            d.text((15,y+40),view,font=font,fill='#17324c')
            # Wrap manually to keep labels away from images.
            labels=[label] if len(label)<24 else label.rsplit(' ',2)
            for j,line in enumerate(labels):d.text((15,y+70+j*21),line,font=font,fill='#4f6478')
            for col,k in enumerate(steps):
                x=left+col*(tile+14)
                d.text((x,y),f'Future step +{k+1}',font=font,fill='#17324c')
                image=Image.fromarray(rows[method][k,v].permute(1,2,0).numpy())
                im.paste(image.resize((tile,tile),Image.Resampling.NEAREST),(x,y+25))
    d.text((20,im.height-54),footer or 'Middle row uses true FUTURE latents only as a diagnostic oracle; bottom row never sees future RGB.',font=font,fill='#4f6478')
    d.text((20,im.height-30),'Recorded-demo diagnostic, NOT an independent rollout or real-world success result.',font=font,fill='#4f6478')
    im.save(path)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('adapter','cache','spatial','data-root','renderer','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stride',type=int,default=4)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    policy=TimestampedTapeInference(a.adapter,device='cuda').model.eval()
    saved=torch.load(a.renderer,map_location='cpu',weights_only=False)
    decoder=ViewDecoder(saved['hidden']).cuda().eval();decoder.load_state_dict(saved['model'])
    data=SpatialData(a.cache,a.spatial);temporal=TemporalData(data,a.data_root)
    pairs=sorted(temporal.plans['recorded'])[::a.stride]
    anchor=(3,180)
    if anchor not in temporal.plans['recorded']:raise ValueError('Fixed visualization context unavailable')
    if anchor not in pairs:pairs.append(anchor)
    scalars={};identities=[]
    def add(k,x):scalars.setdefault(k,[]).append(x.cpu())
    for start in range(0,len(pairs),12):
        batch=pairs[start:start+12]
        v,s,task,actions,future,q,sp,dt=temporal.batch(batch,'recorded')
        pred,out=policy(v,s,task,sp,dt)
        predicted=policy.base.world(v,s,task,pred,out['context'])['future']
        real_action=policy.base.world(v,s,task,actions,out['context'])['future']
        hold_action=policy.base.world(v,s,task,s[:,-1,None].expand_as(actions),out['context'])['future']
        still=v[:,-1,None].expand_as(future)
        truth=torch.stack([data.episodes[i]['pixels'][t+1:t+data.h+1] for i,t in batch]).cuda().float()/127.5-1
        recon=decoder.dual(future)
        decoded=decoder.dual(predicted)
        decoded_still=decoder.dual(still)
        for key,value in [('predicted_action',predicted),('recorded_action',real_action),('hold_action',hold_action),('persistence',still)]:
            add('latent_mse_'+key,(value-future).square().mean((1,3)))
        for key,value in [('oracle_reconstruction',recon),('prediction',decoded),('decoded_persistence',decoded_still)]:
            add('pixel_mae_'+key,(value-truth).abs().mean((1,3,4,5))*127.5)
        current_pixels=torch.stack([data.episodes[i]['pixels'][temporal.plans['recorded'][(i,t)]['camera'][view][-1],view]
            for i,t in batch for view in range(2)]).reshape(len(batch),2,3,128,128).cuda().float()/127.5-1
        add('pixel_mae_raw_persistence',(current_pixels[:,None]-truth).abs().mean((1,3,4,5))*127.5)
        add('forecast_action_sensitivity',(real_action-hold_action).square().mean((1,3)))
        identities.extend(batch)
        if anchor in batch:
            j=batch.index(anchor)
            sheet([pixels(truth[j]),pixels(recon[j]),pixels(decoded[j])],a.output/'grasp_future_diagnostic.png',
                  'LiteC-WAM | Decoder vs. dynamics diagnostic')
            torch.save(dict(episode=data.episodes[anchor[0]]['recording'],anchor=anchor[1],
                truth=pixels(truth[j]),oracle_reconstruction=pixels(recon[j]),prediction=pixels(decoded[j]),
                predicted_latent=predicted[j].cpu(),true_future_latent=future[j].cpu(),
                predicted_actions=pred[j].cpu(),recorded_actions=actions[j].cpu()),a.output/'grasp_future_raw.pt')
    arrays={k:torch.cat(v).numpy() for k,v in scalars.items()}
    # Report moving windows separately, selected by observed future change, not model performance.
    activity=arrays['pixel_mae_raw_persistence'].mean(1)
    moving=activity>=np.quantile(activity,.75)
    summaries={}
    for name,mask in [('all',np.ones(len(activity),dtype=bool)),('top_quartile_visual_change',moving)]:
        summaries[name]=dict(windows=int(mask.sum()),per_view_global_right_wrist={k:v[mask].mean(0).tolist() for k,v in arrays.items()})
    report=dict(summaries=summaries,adapter=str(a.adapter),renderer=str(a.renderer),
        visualization_anchor=list(anchor),window_sampling_stride=a.stride,
        scope='Recorded demonstration diagnosis. Policy was fitted on these demos; NOT held-out policy generalization.',
        oracle_future_latents_only_used_for_diagnostic=True,robot_commands_sent=False,
        pixel_mae_units='Mean absolute pixel error on 0..255 RGB',
        forecast_actions='Raw final policy actions, no clipping or trajectory substitution')
    np.savez_compressed(a.output/'per_window_metrics.npz',identities=np.array(identities),**arrays)
    (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
