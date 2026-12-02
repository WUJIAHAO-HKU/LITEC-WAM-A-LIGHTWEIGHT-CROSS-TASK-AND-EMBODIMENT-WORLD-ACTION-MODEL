"""Timestamped candidate inference; returns proposals only, no robot imports.

This module does not replace TapeInPolicy or any deployed control entry point.
"""
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).parent/'local_runtime'))
from tape_time_alignment import align_history
from tape_input_quality import validate_rgb_visibility
from tape_time_adapter import TimeAwareTapePolicy
from train_multitask import load_policy
from so101_wam import normalize,denormalize


class TimestampedTapeInference:
    def __init__(self,adapter_checkpoint,device='cpu',base_override=None):
        pack=torch.load(adapter_checkpoint,map_location='cpu',weights_only=False)
        if pack.get('schema')!='tape_time_adapter_v1_NOT_DEPLOYABLE' or pack.get('execution_authorized') is not False:
            raise ValueError('Expected explicitly non-deployable timing candidate')
        if pack.get('local_bundle_v1'):
            from cache_timestamped_shadow import tensor_digest
            if base_override is None:raise ValueError('Verified local base is required')
            base,saved=load_policy(Path(base_override),device)
            if tensor_digest(base.state_dict())!=pack['original_model_digest']:raise ValueError('Local base does not match export')
            if saved['model_config']!=pack['target_model_config']:raise ValueError('Base architecture changed')
            allowed={f'spatial_observation_adapter.{i}.0.weight' for i in range(2)}
            if set(pack['base_delta'])-allowed:raise ValueError('Unexpected base delta')
            base.load_state_dict(pack['base_delta'],strict=False)
            if tensor_digest(base.state_dict())!=pack['target_model_digest']:raise ValueError('Reconstructed base mismatch')
        else:
            if base_override is not None:raise ValueError('Override needs verified bundle')
            base,saved=load_policy(Path(pack['source_checkpoint']),device)
            if saved.get('step')!=pack['source_step']:raise ValueError('Base checkpoint changed')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        self.model=TimeAwareTapePolicy(base,pack['width']).to(device).eval()
        self.model.adapter.load_state_dict(pack['adapter'],strict=True)
        self.device=device;self.step=pack['step']
        self._feature_cache={}

    @torch.inference_mode()
    def warmup(self):
        h=self.model.base.hidden;device=self.device
        # Live incremental arrivals differ from the original ten-frame batch.
        for count in (1,2,5,10):
            for _ in range(2):
                self.model.base.backbone.visual.net(torch.zeros(count,3,64,64,device=device))
        x=torch.zeros(10,3,64,64,device=device)
        grid=self.model.base.backbone.visual.net(x)
        v=grid.mean((-2,-1)).reshape(1,5,2,h)
        sp=(grid-grid.mean((-2,-1),keepdim=True)).reshape(1,5,2,h,4,4)
        self.model(v,torch.zeros(1,5,12,device=device),torch.ones(1,device=device,dtype=torch.long),
                   sp,torch.zeros(1,5,7,device=device))

    @torch.inference_mode()
    def prepare_packets(self, packets):
        """Incrementally encode immutable receipts; never refresh their age."""
        started=time.perf_counter();missing={}
        for role,packet in packets:
            im=packet['payload'];key=(role,packet['sequence'],packet['time'])
            if role not in ('global','wrist') or not np.isfinite(packet['time']):
                raise ValueError('Invalid physical-view packet')
            if not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3:
                raise ValueError('Buffer must contain physical-view uint8 RGB frames')
            if key not in self._feature_cache:missing[key]=im
        if missing:
            array=np.stack([cv2.resize(im,(64,64),interpolation=cv2.INTER_AREA) for im in missing.values()])
            x=torch.as_tensor(array,device=self.device).permute(0,3,1,2).float()/127.5-1
            grid=self.model.base.backbone.visual.net(x);mean=grid.mean((-2,-1))
            centered=(grid-mean[...,None,None]).half().float()
            for key,mu,spatial in zip(missing,mean,centered):self._feature_cache[key]=(mu,spatial)
        while len(self._feature_cache)>256:self._feature_cache.pop(next(iter(self._feature_cache)))
        return dict(encoded_packets=len(missing),preparation_seconds=time.perf_counter()-started)

    @torch.inference_mode()
    def predict_buffer(self,buffer,*,now=None,clock=time.monotonic):
        start=clock();now=start if now is None else now
        # Callers must serialize buffer updates during this short snapshot.
        cameras={r:list(items) for r,items in buffer.cameras.items()}
        states=list(buffer.states)
        if not states:raise ValueError('Missing measured state')
        plan=align_history(cameras,states,states[-1]['time'],now)
        global_ids=plan['camera_indices']['global'];wrist_ids=plan['camera_indices']['wrist']
        preparation=self.prepare_packets([(role,cameras[role][i]) for role in ('global','wrist')
                                           for i in plan['camera_indices'][role]])
        visual=[];maps=[]
        quality={}
        for role,ids in zip(('global','wrist'),(global_ids,wrist_ids)):
            rgb=[cameras[role][i]['payload'] for i in ids]
            if any(not isinstance(im,np.ndarray) or im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3 for im in rgb):
                raise ValueError('Buffer must contain physical-view uint8 RGB frames')
            quality[role]=validate_rgb_visibility(rgb[-1],role)
            keys=[(role,cameras[role][i]['sequence'],cameras[role][i]['time']) for i in ids]
            visual.append(torch.stack([self._feature_cache[k][0] for k in keys]))
            maps.append(torch.stack([self._feature_cache[k][1] for k in keys]))
        while len(self._feature_cache)>256:self._feature_cache.pop(next(iter(self._feature_cache)))
        q=np.asarray([states[i]['payload'] for i in plan['state_indices']],dtype=np.float32)
        low=np.array([-100]*5+[0]+[-100]*5+[0])
        if q.shape!=(5,12) or not np.isfinite(q).all() or np.any(q<low-.01) or np.any(q>100.01):
            raise ValueError('Invalid native joint observations')
        state=normalize(torch.as_tensor(q,device=self.device))[None]
        dt=torch.tensor(plan['timing'],device=self.device,dtype=state.dtype)[None]
        task=torch.tensor([1],device=self.device)
        pred,_=self.model(torch.stack(visual,1)[None],state,task,torch.stack(maps,1)[None],dt)
        raw=denormalize(pred)[0].cpu().numpy()
        if not np.isfinite(raw).all():raise ValueError('Nonfinite action proposal')
        elapsed=clock()-start
        # Recheck the exact selected inputs, NOT a newer buffer after inference.
        stamps=[states[plan['state_indices'][-1]]['time']]
        stamps += [cameras[r][plan['camera_indices'][r][-1]]['time'] for r in ('global','wrist')]
        fresh=all(0<=now+elapsed-t<=.15 for t in stamps)
        over=float(np.maximum(np.maximum(low-raw,raw-100.),0).max())
        return dict(raw_actions=raw,alignment=plan,adapter_step=self.step,input_now=now,
                    image_quality=quality,
                    encoding=preparation,oldest_input_age_after_inference_s=max(now+elapsed-t for t in stamps),
                    inference_seconds=elapsed,post_inference_freshness_passed=fresh,
                    raw_domain_overshoot_native=over,action_period_s=.094,
                    execution_authorized=False,robot_commands_sent=False)
