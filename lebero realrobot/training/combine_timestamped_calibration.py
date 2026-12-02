import argparse
from pathlib import Path
import torch
p=argparse.ArgumentParser()
p.add_argument('--scene',type=Path,action='append',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
packs=[torch.load(x,map_location='cpu',weights_only=False) for x in a.scene]
for pack in packs:
    if pack['schema']!='timestamped_unlabelled_shadow_v1' or pack['has_action_labels'] is not False:
        raise ValueError('Only unlabelled timestamped observations')
    if pack['backbone_digest']!=packs[0]['backbone_digest']:raise ValueError('Encoder mismatch')
    if any(k in pack for k in ('actions','future','target_actions')):raise ValueError('Unexpected targets')
merged={k:torch.cat([x[k] for x in packs]) for k in ('visual','spatial','state','timing')}
merged.update(schema=packs[0]['schema'],has_action_labels=False,backbone_digest=packs[0]['backbone_digest'],
              frames=[i for x in packs for i in x['frames']],times=[i for x in packs for i in x['times']],
              sources=[str(x) for x in a.scene],scope='Training calibration inputs; NOT held-out validation')
merged['augmentation_group']=[f'{source}:{frame}' for source,pack in enumerate(packs) for frame in pack['frames']]
torch.save(merged,a.output)
print('CALIBRATION_SAMPLES',len(merged['state']),flush=True)
