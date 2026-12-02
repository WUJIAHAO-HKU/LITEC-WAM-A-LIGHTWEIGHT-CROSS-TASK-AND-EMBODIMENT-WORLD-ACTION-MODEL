import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData

root=Path(__file__).resolve().parent
folder=root/'command_refeedback_20260921_v1'
payload=torch.load(folder/'latency_input.pt',map_location='cpu',weights_only=False)
cfg=json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
resolve=lambda x:(root/x).resolve()
data=SpatialData(resolve(cfg['cache']),resolve(cfg['spatial']))
temporal=TemporalData(data,resolve(cfg['data_root']))
ei,j=payload['pair'];ep=data.episodes[ei];plan=temporal.plans['recorded'][(ei,j)]
images=[];refs=[]
for h in range(5):
    for vi,role in enumerate(('global','wrist')):
        row=temporal.rows[ei][plan['camera'][vi][h]]
        path=resolve(cfg['data_root'])/ep['recording']/row['images'][ep['mapping'][role]]
        bgr=cv2.imread(str(path))
        if bgr is None:raise ValueError(str(path))
        images.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));refs.append(str(path))
target=folder/'latency_rgb.pt'
if target.exists():raise FileExistsError(target)
torch.save(dict(rgb=np.stack(images),refs=refs,recording=ep['recording'],pair=payload['pair']),target)
print('EXPORTED',ep['recording'],j,flush=True)
