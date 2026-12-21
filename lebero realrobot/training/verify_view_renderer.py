"""Check the auxiliary renderer's source encoder against the current policy."""
import argparse
import json
from pathlib import Path
import torch
from cache_timestamped_shadow import tensor_digest

p=argparse.ArgumentParser()
for name in ('source-policy','target-policy','renderer','output'):
    p.add_argument('--'+name,type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise FileExistsError(a.output)
hashes=[]
for path in (a.source_policy,a.target_policy):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    prefix='backbone.visual.'
    weights={k[len(prefix):]:v for k,v in checkpoint['model'].items() if k.startswith(prefix)}
    if not weights:raise ValueError('Missing visual encoder')
    hashes.append(tensor_digest(weights))
if hashes[0]!=hashes[1]:raise ValueError('Renderer source and policy visual encoders differ')
renderer=torch.load(a.renderer,map_location='cpu',weights_only=False)
report=dict(source_policy=str(a.source_policy),target_policy=str(a.target_policy),
    renderer=str(a.renderer),visual_encoder_digest=hashes[0],encoder_matches=True,
    renderer_weights_digest=tensor_digest(renderer['model']),
    decoder_metadata={k:v for k,v in renderer.items() if k!='model'},
    scope='Same frozen visual encoder; this does NOT establish forecast fidelity in new scenes.')
a.output.write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
