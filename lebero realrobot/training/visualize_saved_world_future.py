"""Actual offline action-conditioned latent forecasts decoded to RGB. No robot I/O."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from infer_tape_temporal import TimestampedTapeInference
from cache_timestamped_shadow import tensor_digest,read_capture_rows
from tape_time_alignment import TimestampHistoryBuffer
from multitask_wam import ViewDecoder
from so101_wam import denormalize


def font(size,bold=False):
    name='arialbd.ttf' if bold else 'arial.ttf'
    candidates=[Path('C:/Windows/Fonts')/name,
        Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')]
    for path in candidates:
        if path.exists():return ImageFont.truetype(str(path),size)
    raise FileNotFoundError('Install Arial or DejaVu Sans for the visualization labels')


def rgb_images(x):
    return ((x.clamp(-1,1)+1)*127.5).round().byte().permute(0,1,3,4,2).cpu().numpy()


def selected_input_frames(capture,frame):
    buffer=TimestampHistoryBuffer()
    for row in read_capture_rows(capture):
        for role,camera in row['camera'].items():
            buffer.add_camera(role,camera['sequence'],camera['received_monotonic'],row['frame'])
        buffer.add_state(row['host_sample_monotonic'],row['native_state'])
        if row['frame']==frame:
            plan=buffer.aligned(row['host_sample_monotonic'])
            return {role:buffer.cameras[role][indices[-1]]['payload']
                    for role,indices in plan['camera_indices'].items()}
    raise ValueError('Anchor missing from original capture')


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('bundle','base','scene','capture','renderer','verification','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--index',type=int,default=-1)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    torch.set_num_threads(4)
    policy=TimestampedTapeInference(a.bundle,base_override=a.base)
    verification=json.loads(a.verification.read_text())
    renderer_saved=torch.load(a.renderer,map_location='cpu',weights_only=False)
    if verification['visual_encoder_digest']!=tensor_digest(policy.model.base.backbone.visual.state_dict()):
        raise ValueError('Visual encoder mismatch')
    if verification['renderer_weights_digest']!=tensor_digest(renderer_saved['model']):
        raise ValueError('Unverified renderer weights')
    decoder=ViewDecoder(renderer_saved['hidden']).eval()
    decoder.load_state_dict(renderer_saved['model'])
    scene=torch.load(a.scene,map_location='cpu',weights_only=False)
    if scene['backbone_digest']!=tensor_digest(policy.model.base.backbone.state_dict()):
        raise ValueError('Cached observation encoder mismatch')
    index=a.index if a.index>=0 else len(scene['state'])+a.index
    v,s,sp,dt=[scene[k][index:index+1].float() for k in ('visual','state','spatial','timing')]
    task=torch.ones(1,dtype=torch.long)
    actions,out=policy.model(v,s,task,sp,dt)
    # The future used internally for feedback is conditioned on the seed actions.
    # Recompute on the final emitted actions to make this paired visualization exact.
    future=policy.model.base.world(v,s,task,actions,out['context'])
    prediction=rgb_images(decoder.dual(future['future'])[0])
    reconstruction=rgb_images(decoder.dual(v[:,-1:])[0])[0]
    frame=int(scene['frames'][index]);a.output.mkdir(parents=True)
    input_frames=selected_input_frames(a.capture,frame)
    observed=[]
    for view,role in enumerate(('global','wrist')):
        observed.append(Image.open(a.capture/role/f'{input_frames[role]:06d}.png').convert('RGB'))
        pixels=cv2.resize(np.array(observed[-1]),(64,64),interpolation=cv2.INTER_AREA)
        x=torch.from_numpy(pixels).permute(2,0,1).float()[None]/127.5-1
        encoded=policy.model.base.backbone.visual.net(x).mean((-2,-1))
        torch.testing.assert_close(encoded[0],v[0,-1,view],atol=1e-4,rtol=1e-5)
        observed[-1].save(a.output/f'{role}_observed.png')
        Image.fromarray(reconstruction[view]).save(a.output/f'{role}_current_reconstruction.png')
        for k,pair in enumerate(prediction):
            Image.fromarray(pair[view]).save(a.output/f'{role}_predicted_step_{k+1:02d}.png')
    selected=[0,2,4,7]
    width,height=1496,752
    sheet=Image.new('RGB',(width,height),'white');draw=ImageDraw.Draw(sheet)
    draw.text((28,19),'LiteC-WAM | Actual offline future prediction',font=font(27,True),fill='#152c44')
    draw.text((28,57),f'Saved capture: {a.capture.name}  |  frame {frame}  |  no robot commands',font=font(16),fill='#506074')
    labels=['Observed RGB at t0','Decoded current latent']+[f'Predicted future: +{k+1} steps' for k in selected]
    tile=224;xs=[28+i*244 for i in range(6)]
    for view,role in enumerate(('Global camera','Right wrist camera')):
        top=99+view*287
        draw.text((28,top),role,font=font(21,True),fill='#152c44')
        pictures=[observed[view],Image.fromarray(reconstruction[view])]+[Image.fromarray(prediction[k,view]) for k in selected]
        for column,(x,img,label) in enumerate(zip(xs,pictures,labels)):
            draw.text((x,top+30),label,font=font(15),fill='#31465c')
            y=top+54
            method=Image.Resampling.LANCZOS if column==0 else Image.Resampling.NEAREST
            tile_image=ImageOps.contain(img,(tile,tile),method=method)
            sheet.paste(tile_image,(x+(tile-tile_image.width)//2,y+(tile-tile_image.height)//2))
    draw.text((28,685),'Forecasts: 128 x 128 native pixels, enlarged without enhancement. No future observations were fed to the model.',font=font(16),fill='#506074')
    draw.text((28,711),'Auxiliary decoder is separate from the policy. Model steps are not guaranteed wall-clock intervals; no task-success claim.',font=font(16),fill='#506074')
    sheet.save(a.output/'future_prediction_comparison.png')
    animation=[]
    for k,pair in enumerate(prediction):
        panel=Image.new('RGB',(540,340),'white');d=ImageDraw.Draw(panel)
        d.text((12,8),f'MODEL PREDICTION  |  future step {k+1}/8',font=font(21,True),fill='#152c44')
        for view,label in enumerate(('Global','Right wrist')):
            x=12+view*264
            d.text((x,38),label,font=font(16),fill='#31465c')
            panel.paste(Image.fromarray(pair[view]).resize((256,256),Image.Resampling.NEAREST),(x,62))
        d.text((12,320),'Offline forecast, not a real camera recording',font=font(14),fill='#506074')
        animation.append(panel)
    animation[0].save(a.output/'predicted_future.gif',save_all=True,append_images=animation[1:],duration=500,loop=0)
    np.savez_compressed(a.output/'raw_inference.npz',
        predicted_actions_native=denormalize(actions)[0].numpy(),
        predicted_future_latent=future['future'][0].numpy(),
        internal_seed_future_latent=out['future'][0].numpy(),
        current_visual_latent=v[0,-1].numpy(),decoded_future_rgb=prediction,
        decoded_current_rgb=reconstruction,timing=dt[0].numpy())
    pixel_change=np.abs(prediction.astype(float)-reconstruction[None].astype(float)).mean((2,3,4))
    report=dict(bundle=str(a.bundle),renderer=str(a.renderer),scene=str(a.scene),
        capture=str(a.capture),sample_index=index,frame=frame,
        exact_last_input_image_frames=input_frames,observed_image_latents_verified=True,
        selection='Last timing-valid context, selected before decoding; not selected by image quality',
        horizon=prediction.shape[0],native_prediction_resolution=[128,128],
        condition='Final predicted raw action chunk and observed causal context only',
        decoder_separate_from_policy=True,ground_truth_future_available=False,
        robot_commands_sent=False,execution_authorized=False,
        mean_pixel_change_from_current_reconstruction_0_255=pixel_change.tolist(),
        notes=['Auxiliary renderer trained on earlier demonstration frames, not these new scene frames.',
               'Same frozen visual encoder verified; decoder quality on this capture is not guaranteed.',
               'Forecasts are not generated by an external image model or retrieved from a demonstration.',
               'Dynamics remain action-conditioned latent forecasts; pixel quality cannot establish successful grasping.'])
    (a.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
