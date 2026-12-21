"""Horizontal global-view perturbation in pixels, NOT a 3D camera-motion model."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F


def shift_global(rgb, dx):
    """Shift content right for positive dx; preserve wrist/history; no wrapping."""
    if rgb.ndim != 6 or rgb.shape[2:] != (2,3,64,64):
        raise ValueError('Expected B,T,2,3,64,64')
    if not isinstance(dx,int) or abs(dx)>8:
        raise ValueError('dx must be an integer between -8 and 8')
    if dx==0:
        return rgb
    original=rgb[:,:,0].float()
    b,t,c,h,w=original.shape
    padded=F.pad(original.reshape(-1,c,h,w),(abs(dx),abs(dx),0,0),mode='replicate')
    start=abs(dx)-dx
    result=rgb.clone().float()
    result[:,:,0]=padded[...,start:start+w].reshape(b,t,c,h,w)
    return result


@torch.no_grad()
def audit_capture(model,pack,device='cuda'):
    from tape_e2e import forward_rgb
    captures={}
    for capture in pack['captures']:
        rgb,state,dt=[capture[k].to(device) for k in ('rgb','state','timing')]
        task=torch.ones(len(rgb),device=device,dtype=torch.long)
        scale=state.new_tensor([100]*5+[50]+[100]*5+[50])
        results={}
        reference=None
        for dx in (0,-6,-4,-2,-1,1,2,4,6):
            pred=torch.cat([forward_rgb(model,shift_global(rgb[s:s+16],dx),state[s:s+16],task[s:s+16],dt[s:s+16])[0]
                            for s in range(0,len(rgb),16)])
            if not torch.isfinite(pred).all():
                raise ValueError('Nonfinite model action')
            if reference is None:
                reference=pred
            change=(pred-reference).abs()*scale
            results[str(dx)]=dict(windows=len(pred),violating_chunks=int((pred.abs()>1+1e-7).any((1,2)).sum()),
                                 max_overshoot_native=float(((pred.abs()-1).relu()*scale).max()),
                                 mean_action_change_native=float(change.mean()),max_action_change_native=float(change.max()),
                                 first_action_change_native=float(change[:,0].mean()))
        captures[capture['capture']]=results
    return dict(scope='Unlabelled recorded real inputs. Shift in 64px model-input coordinates, positive moves image contents right. No correctness/success labels. Fixed sweep, not a chosen deployment correction.',
                captures=captures,robot_commands_sent=False,execution_authorized=False)


def main():
    from infer_tape_e2e import load_candidate
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    model,_=load_candidate(a.checkpoint,'cuda')
    pack=torch.load(a.capture,map_location='cpu',weights_only=False)
    report=audit_capture(model,pack)
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
