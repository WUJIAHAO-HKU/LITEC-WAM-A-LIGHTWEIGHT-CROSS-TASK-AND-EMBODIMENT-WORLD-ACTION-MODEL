"""Raw-RGB tape-in policy interface. Offline inference only; never opens robot I/O."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from train_multitask import load_policy
from so101_wam import normalize, denormalize, SIDES, JOINTS

LOW = np.array([-100]*5+[0]+[-100]*5+[0], dtype=np.float32)
HIGH = np.full(12, 100., dtype=np.float32)


def validate_history(global_rgb, wrist_rgb, states, context=5):
    q = np.asarray(states, dtype=np.float32)
    if q.shape != (context, 12) or not np.isfinite(q).all():
        raise ValueError('Need finite native states shaped (5,12), not degrees or normalized [-1,1] states')
    if np.any(q < LOW-.01) or np.any(q > HIGH+.01):
        raise ValueError('Measured state outside native joint domain')
    for stream in (global_rgb, wrist_rgb):
        if len(stream) != context:
            raise ValueError('Need exactly five measured frames; do not silently pad history')
        for rgb in stream:
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError('Images must be uint8 HWC RGB arrays')
            if min(rgb.shape[:2]) < 32:
                raise ValueError('Image is too small')
    return q


def bound_output(raw, max_overshoot=2.):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (8,12) or not np.isfinite(raw).all():
        raise ValueError('Nonfinite or malformed predicted action chunk')
    bounded = np.clip(raw, LOW, HIGH)
    correction = float(np.abs(raw-bounded).max())
    if correction > max_overshoot:
        raise ValueError(f'Model output outside domain by {correction:.3f} native units; reject chunk')
    return bounded, correction, int(np.count_nonzero(raw != bounded))


class TapeInPolicy:
    def __init__(self, checkpoint, device='cuda'):
        # Match the training/cache precision policy, including cuDNN convolutions.
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        self.model, self.saved = load_policy(checkpoint, device)
        self.model.eval()
        self.device = torch.device(device)
        episodes = self.saved['task_manifest']['episodes']
        if not episodes or any(ep['task_id'] != 1 or ep['task'] != 'tape_in' for ep in episodes):
            raise ValueError('Expected a tape-in specialist checkpoint with verified episode mapping')

    @torch.inference_mode()
    def warmup(self):
        """Initialize GPU kernels before accepting live frames. Never return actions.

Neutral tensors are runtime warmup only, not training data or task observations.
They are not evidence of task readiness or a substitute for live preflight.
"""
        start=time.perf_counter();c=self.model.backbone.context_frames
        x=torch.zeros((c,3,64,64),device=self.device)
        grid=self.model.backbone.visual.net(x);mean=grid.mean((-2,-1))
        v=torch.stack([mean,mean],1)[None]
        s=torch.zeros((1,c,12),device=self.device)
        task=torch.tensor([1],device=self.device)
        extra={}
        if getattr(self.model,'model_variant',None)=='spatial_tape_v1':
            centered=(grid-mean[...,None,None]).half().float()
            extra['spatial']=torch.stack([centered,centered],1)[None]
        out=self.model(v,s,task,**extra)
        action=self.model.flow_prediction(out)
        forecast=self.model.world(v,s,task,action,out['context'])
        if not torch.isfinite(action).all() or not torch.isfinite(forecast['future']).all():
            raise RuntimeError('Nonfinite warmup output; inference service not ready')
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        return time.perf_counter()-start

    @torch.no_grad()
    def predict(self, global_rgb, wrist_rgb, native_states):
        q = validate_history(global_rgb, wrist_rgb, native_states, self.model.backbone.context_frames)
        features = []
        spatial_features = []
        for stream in (global_rgb, wrist_rgb):
            frames = np.stack([cv2.resize(rgb, (64,64), interpolation=cv2.INTER_AREA) for rgb in stream])
            x = torch.as_tensor(frames, device=self.device).permute(0,3,1,2).float()/127.5-1
            if getattr(self.model,'model_variant',None)=='spatial_tape_v1':
                grid=self.model.backbone.visual.net(x)
                features.append(grid.mean((-2,-1)))
                spatial_features.append((grid-grid.mean((-2,-1),keepdim=True)).half().float())
            else:
                features.append(self.model.backbone.visual(x))
        v = torch.stack(features,1)[None]
        s = normalize(torch.as_tensor(q, device=self.device))[None]
        task = torch.tensor([1], device=self.device)
        extra={'spatial':torch.stack(spatial_features,1)[None]} if spatial_features else {}
        out = self.model(v,s,task,**extra)
        raw = denormalize(self.model.flow_prediction(out))[0].cpu().numpy()
        action, correction, clipped = bound_output(raw)
        # Recompute the world forecast using exactly the returned bounded actions.
        coded = normalize(torch.as_tensor(action, device=self.device))[None]
        world = self.model.world(v,s,task,coded,out['context'])
        if not torch.isfinite(world['future']).all() or not torch.isfinite(world['next_state']).all():
            raise RuntimeError('Nonfinite world forecast')
        return {'actions':action, 'future_latent':world['future'][0].cpu().numpy(),
                'predicted_native_states':denormalize(world['next_state'])[0].cpu().numpy(),
                'raw_actions':raw, 'domain_correction_max_native':correction, 'clipped_elements':clipped}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','recording','output'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--frame',type=int,required=True)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(3)
    model=TapeInPolicy(args.checkpoint,args.device)
    matches=[ep for ep in model.saved['task_manifest']['episodes'] if ep['recording']==args.recording.name]
    if len(matches)!=1:
        raise ValueError('Recording has no content-verified camera mapping in checkpoint manifest')
    info=matches[0]
    if info['physical_views'] != ['global','wrist']:
        raise ValueError('Unexpected physical view ordering')
    meta=json.loads((args.recording/'metadata.json').read_text())
    if [meta['camera_mapping'][role] for role in info['views']] != info['expected_indices']:
        raise ValueError('Stored camera mapping differs from verified manifest')
    rows=[json.loads(x) for x in (args.recording/'trajectory.jsonl').read_text().splitlines() if x.strip()]
    c=model.model.backbone.context_frames
    if not c-1 <= args.frame < len(rows):
        raise ValueError('Need five real past/current observations')
    history=rows[args.frame-c+1:args.frame+1]
    streams=[]
    for role in info['views']:
        images=[]
        for row in history:
            bgr=cv2.imdecode(np.fromfile(args.recording/row['images'][role],dtype=np.uint8),cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError('Missing image')
            images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        streams.append(images)
    states=[[row['follower_actual'][side][joint] for side in SIDES for joint in JOINTS] for row in history]
    started=time.perf_counter()
    pred=model.predict(*streams,states)
    result={k:(val.tolist() if isinstance(val,np.ndarray) else val) for k,val in pred.items() if k!='future_latent'}
    result.update(recording=args.recording.name, frame=args.frame, task_id=1,
                  checkpoint=str(args.checkpoint), checkpoint_step=model.saved['step'],
                  action_joint_order=[s+'/'+j for s in SIDES for j in JOINTS],
                  units='LeRobot native normalized control units, not degrees',
                  future_latent_shape=list(pred['future_latent'].shape),
                  measured_sample_period_s=float(np.median(np.diff([row['t'] for row in rows]))),
                  inference_seconds=time.perf_counter()-started,
                  robot_commands_sent=False, observation_source='stored recording, NOT live camera',
                  deployment_status='Prediction interface only. Hardware limits/contact/stop/freshness checks remain required.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('actions','raw_actions','predicted_native_states')}))


if __name__=='__main__': main()
