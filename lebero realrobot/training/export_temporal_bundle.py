"""Small verified bundle for local read-only inference, not deployment."""
import argparse
from pathlib import Path
import torch
from cache_timestamped_shadow import tensor_digest
p=argparse.ArgumentParser()
for k in ('adapter','original-base','output'):p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
pack=torch.load(a.adapter,map_location='cpu',weights_only=False)
base=torch.load(a.original_base,map_location='cpu',weights_only=False)
target=torch.load(pack['source_checkpoint'],map_location='cpu',weights_only=False)
if set(base['model'])!=set(target['model']):raise ValueError('Changed model schema')
delta={k:v for k,v in target['model'].items() if not torch.equal(v,base['model'][k])}
allowed={f'spatial_observation_adapter.{i}.0.weight' for i in range(2)}
if set(delta)-allowed:raise ValueError('Unexpected changed base weights')
bundle={k:v for k,v in pack.items() if k!='optimizer'}
bundle.update(local_bundle_v1=True,base_delta=delta,
              original_model_digest=tensor_digest(base['model']),
              target_model_digest=tensor_digest(target['model']),
              target_model_config=target['model_config'])
torch.save(bundle,a.output)
print('BUNDLE',a.output,'STEP',pack['step'],'DELTA_KEYS',list(delta),flush=True)
