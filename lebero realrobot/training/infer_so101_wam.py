"""Offline/native SO-101 WAM inference. Never connects a robot or serial port."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import SO101WAM, build_backbone, normalize, denormalize, SIDES, JOINTS


class SO101Policy:
    def __init__(self,checkpoint,device='cuda'):
        self.device=torch.device(device)
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        core=build_backbone({'model_config':saved['model_config'],
              'model':{k[len('backbone.'):]:v for k,v in saved['model'].items() if k.startswith('backbone.')}})
        self.model=SO101WAM(core,saved['rank']).to(self.device)
        self.model.load_state_dict(saved['model'],strict=True); self.model.eval()

    @torch.no_grad()
    def predict(self,front_rgb,left_wrist_rgb,states):
        c=self.model.backbone.context_frames
        if len(front_rgb)!=c or len(left_wrist_rgb)!=c or np.asarray(states).shape!=(c,12):
            raise ValueError('Expected five synchronized past/current views and 12-joint state vectors')
        features=[]
        for stream in (front_rgb,left_wrist_rgb):
            images=np.stack([cv2.resize(x,(64,64),interpolation=cv2.INTER_AREA) for x in stream])
            tensor=torch.as_tensor(images,device=self.device).permute(0,3,1,2).float()/127.5-1
            features.append(self.model.backbone.visual(tensor))
        visual=torch.stack(features,1)[None]
        state=normalize(torch.as_tensor(np.asarray(states),device=self.device,dtype=torch.float32))[None]
        out=self.model(visual,state)
        native=denormalize(self.model.flow_prediction(out))[0].float().cpu().numpy()
        if not np.isfinite(native).all(): raise RuntimeError('Nonfinite action')
        native=np.clip(native,[-100,-100,-100,-100,-100,0]*2,[100]*12)
        return native, out['future'][0].float().cpu().numpy()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--recording',type=Path,required=True)
    p.add_argument('--frame',type=int,default=100); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); policy=SO101Policy(args.checkpoint)
    rows=[json.loads(x) for x in (args.recording/'trajectory.jsonl').read_text().splitlines() if x.strip()]
    if not 0<=args.frame<len(rows): raise ValueError('Frame outside recording')
    history=rows[max(0,args.frame-4):args.frame+1]
    history=[history[0]]*(5-len(history))+history
    def images(role):
        frames=[]
        for row in history:
            image=cv2.imread(str(args.recording/row['images'][role]))
            if image is None: raise ValueError('Missing current/past RGB')
            frames.append(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        return frames
    state=[[r['follower_actual'][s][j] for s in SIDES for j in JOINTS] for r in history]
    actions,latent=policy.predict(images('front'),images('right_wrist'),state)
    result={'frame':args.frame,'action_joint_order':[s+'/'+j for s in SIDES for j in JOINTS],
            'action_chunks':actions.tolist(),'future_latent_shape':list(latent.shape),
            'units':'LeRobot normalized joint units, not degrees','robot_commands_sent':False}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)); print(json.dumps(result))


if __name__=='__main__': main()
