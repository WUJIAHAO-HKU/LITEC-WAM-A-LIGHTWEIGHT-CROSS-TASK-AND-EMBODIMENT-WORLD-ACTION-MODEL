"""Replace only the tape-in record; explicitly mark it as adapted, not held-out."""
import argparse
import copy
import hashlib
from pathlib import Path
import torch
from multitask_data import split_frames


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','latest','output'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    data=torch.load(a.base,map_location='cpu',weights_only=False)
    latest=torch.load(a.latest,map_location='cpu',weights_only=False)
    ep=latest['episodes'][0];ep['task']='tape_in'
    assert ep['task_id']==1 and ep['recording']=='trajectory_20260922_141658'
    labels,splits=split_frames(len(ep['state']),data['context'],data['horizon'])
    coverage={key:{j for t in ts for j in range(t-data['context']+1,t+data['horizon']+1)} for key,ts in splits.items()}
    assert not coverage['train']&coverage['dev'] and not coverage['train']&coverage['test'] and not coverage['dev']&coverage['test']
    ep.update(frame_split=torch.from_numpy(labels),splits=splits)
    data['episodes'][1]=ep
    spec=data['manifest']['episodes'][1]
    spec.update(recording=ep['recording'],views=['front','left_wrist'],physical_views=['global','left_wrist'],expected_indices=[3,2])
    data['evaluation_scope']='Latest tape recording is now adapted. Previously inspected data; no independent generalization claim.'
    data['source_sha256']={'base':hashlib.sha256(a.base.read_bytes()).hexdigest(),'latest':hashlib.sha256(a.latest.read_bytes()).hexdigest()}
    torch.save(data,a.output)
    print({e['recording']:{k:len(v) for k,v in e['splits'].items()} for e in data['episodes']},flush=True)


if __name__=='__main__':main()
