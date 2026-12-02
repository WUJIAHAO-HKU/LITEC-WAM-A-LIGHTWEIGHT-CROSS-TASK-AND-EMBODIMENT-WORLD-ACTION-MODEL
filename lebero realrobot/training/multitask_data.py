"""Explicit camera remapping and purged frame-disjoint within-episode splits."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from so101_wam import build_backbone,normalize,JOINTS,SIDES


def split_frames(n,c=5,h=8):
    labels=np.zeros(n,dtype=np.int64)
    # Fixed before model fitting. Two development blocks and two test blocks.
    width=max(22,int(n*.05))
    for fraction,label in [(.18,1),(.38,2),(.60,1),(.82,2)]:
        lo=int(n*fraction)
        labels[lo:lo+width]=label
    splits={name:[] for name in ('train','dev','test')}
    for t in range(c-1,n-h):
        interval=labels[t-c+1:t+h+1]
        for code,name in enumerate(splits):
            if np.all(interval==code): splits[name].append(t)
    if any(not value for value in splits.values()): raise ValueError('Empty split')
    return labels,splits


def make_cache(manifest,data_root,base,output):
    if output.exists(): raise FileExistsError(output)
    torch.set_num_threads(4)
    payload=torch.load(base,map_location='cpu',weights_only=False)
    model=build_backbone(payload).cuda().eval()
    specification=json.loads(manifest.read_text(encoding='utf-8'))
    episodes=[]
    for item in specification['episodes']:
        folder=data_root/item['recording']
        meta=json.loads((folder/'metadata.json').read_text())
        rows=[json.loads(line) for line in (folder/'trajectory.jsonl').read_text().splitlines() if line.strip()]
        if not meta['complete'] or meta['sample_count']!=len(rows): raise ValueError('Incomplete data')
        if [meta['camera_mapping'][role] for role in item['views']]!=item['expected_indices']:
            raise ValueError('Camera indices differ from content-verified mapping')
        q=torch.tensor([[r['follower_actual'][s][j] for s in SIDES for j in JOINTS] for r in rows])
        a=torch.tensor([[r['follower_goal'][s][j] for s in SIDES for j in JOINTS] for r in rows])
        state,action=normalize(q),normalize(a)
        if not torch.isfinite(state).all() or not torch.isfinite(action).all(): raise ValueError('Invalid joint data')
        if state.abs().max()>1.001 or action.abs().max()>1.001: raise ValueError('Joint units differ')
        time=np.array([r['t'] for r in rows])
        if np.any(np.diff(time)<=0): raise ValueError('Timestamps not increasing')
        features=[]; pixels=[]; audits={}
        for role in item['views']:
            images=[]; raw64=[]; ages=[]; sequences=[]
            for row in rows:
                image=cv2.imdecode(np.fromfile(folder/row['images'][role],dtype=np.uint8),cv2.IMREAD_COLOR)
                if image is None: raise ValueError('Unreadable image')
                rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                images.append(cv2.resize(rgb,(128,128),interpolation=cv2.INTER_AREA))
                raw64.append(cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA))
                ages.append(row['sampled_monotonic']-row['camera'][role]['captured_monotonic'])
                sequences.append(row['camera'][role]['sequence'])
            values=torch.from_numpy(np.stack(raw64)).permute(0,3,1,2)
            with torch.no_grad():
                latent=torch.cat([model.visual(x.cuda().float()/127.5-1).cpu() for x in values.split(128)])
            features.append(latent)
            pixels.append(torch.from_numpy(np.stack(images)).permute(0,3,1,2))
            audits[role]={'unique_sequences':len(set(sequences)),'frames':len(rows),
                          'capture_age_min_s':min(ages),'capture_age_max_s':max(ages)}
        labels,splits=split_frames(len(rows),model.context_frames,model.horizon)
        episode={'task_id':item['task_id'],'task':item['task'],'recording':item['recording'],
                 'visual':torch.stack(features,1),'pixels':torch.stack(pixels,1),
                 'state':state,'action':action,'time':torch.from_numpy(time),
                 'frame_split':torch.from_numpy(labels),'splits':splits,'camera_audit':audits,
                 'mapping':dict(zip(item['physical_views'],item['views']))}
        episodes.append(episode)
        print('DATA '+json.dumps({'task':item['task'],'frames':len(rows),'splits':{k:len(v) for k,v in splits.items()},'mapping':episode['mapping']}),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'schema':'litec-wam.three-task-cache.v1','episodes':episodes,'manifest':specification,
                'base_checkpoint':str(base),'model_config':payload['model_config'],
                'context':model.context_frames,'horizon':model.horizon,
                'evaluation_scope':'Purged within-demonstration held-out blocks, NOT independent episodes or real-world success.'},output)


class RealDataset:
    def __init__(self,path,device='cuda'):
        self.payload=torch.load(path,map_location='cpu',weights_only=False)
        self.episodes=self.payload['episodes']
        self.device=torch.device(device)
        self.c,self.h=self.payload['context'],self.payload['horizon']
        for ep in self.episodes:
            for key in ('visual','state','action'):
                ep[key]=ep[key].to(self.device)

    def batch(self,pairs):
        result=[[] for _ in range(6)]
        for episode_id,t in pairs:
            ep=self.episodes[int(episode_id)]
            values=(ep['visual'][t-self.c+1:t+1],ep['state'][t-self.c+1:t+1],
                    torch.tensor(ep['task_id'],device=self.device),ep['action'][t:t+self.h],
                    ep['visual'][t+1:t+self.h+1],ep['state'][t+1:t+self.h+1])
            for target,value in zip(result,values): target.append(value)
        return tuple(torch.stack(part) for part in result)

    def sample(self,n,rng,split='train'):
        tasks=rng.integers(len(self.episodes),size=n)
        return self.batch([(int(i),int(rng.choice(self.episodes[i]['splits'][split]))) for i in tasks])

    def pairs(self,split,task=None):
        return [(i,t) for i,ep in enumerate(self.episodes) if task is None or ep['task_id']==task for t in ep['splits'][split]]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('manifest','data-root','base','output'): p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    make_cache(a.manifest,a.data_root,a.base,a.output)
