"""Full demonstration translation audit, plus separately unlabelled real scenes."""
import argparse
import json
from pathlib import Path
import cv2
import torch
from infer_tape_e2e import load_candidate
from tape_boundary_audit import SavedScenes
from tape_e2e import forward_rgb
from global_view_shift import shift_global,audit_capture
from validate_command_future_feedback import metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model,_=load_candidate(a.baseline,'cuda')
    scenes=SavedScenes()
    pairs=scenes.pairs['recorded']
    blocks=[scenes.batch(pairs[s:s+32]) for s in range(0,len(pairs),32)]
    capture=torch.load(a.capture,map_location='cpu',weights_only=False)
    report=dict(scope='Full existing demonstration diagnostics, no independent task success; current capture is input-only and excluded from this training and checkpoint selection.',
                checkpoint=str(a.checkpoint),baseline=str(a.baseline),models={},robot_commands_sent=False,execution_authorized=False)
    with torch.inference_mode():
        for name in ('baseline','candidate'):
            if name=='candidate':
                saved=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
                model.load_state_dict(saved['model'],strict=True)
            result={}
            clean=None
            for dx in (0,-6,-4,-2,2,4,6):
                predictions=[]
                targets=[]
                for rgb,state,task,dt,target in blocks:
                    predictions.append(forward_rgb(model,shift_global(rgb,dx),state,task,dt)[0])
                    targets.append(target)
                pred,target=torch.cat(predictions),torch.cat(targets)
                if not torch.isfinite(pred).all():
                    raise ValueError('Nonfinite prediction')
                if clean is None:
                    clean=pred
                scale=pred.new_tensor([100]*5+[50]+[100]*5+[50])
                result[str(dx)]=dict(windows=len(pairs),**metrics(pred,target),
                                     change_from_clean_mae=float(((pred-clean).abs()*scale).mean()))
            report['models'][name]=dict(demonstrations=result,current_scene=audit_capture(model,capture))
            print(name,json.dumps({dx:{k:m[k] for k in ('first_mae','chunk_mae','violating_chunks','change_from_clean_mae')}
                                   for dx,m in result.items()}),flush=True)
            print(name,'CURRENT_SCENE',json.dumps(report['models'][name]['current_scene']),flush=True)
    a.output.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
