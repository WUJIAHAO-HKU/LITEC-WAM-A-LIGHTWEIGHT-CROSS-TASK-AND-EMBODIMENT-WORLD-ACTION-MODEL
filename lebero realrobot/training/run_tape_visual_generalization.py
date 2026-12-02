"""Bounded offline augmentation pipeline. Never deploys or opens robot hardware."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--steps',type=int,default=8000)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 500<=a.steps<=16000:raise ValueError('Bounded run required')
    a.output.mkdir()
    train=a.root/'training'
    base=train/'tape_four_episodes_225720_v1'
    repair=train/'tape_precision_repair_20260920_v1'
    source=train/'tape_convergence_20260920_v1/deploy_step882500.pt'
    warm=repair/'candidate_full_precision_step1000.pt'
    appearance=a.output/'independent_views.pt'
    scene=a.output/'lit_scene_SELECTION_ONLY.pt'
    commands=[
        ['cache_tape_visual_variations.py','--cache',base/'real_cache.pt','--checkpoint',source,
         '--data-root',a.root/'data','--output',appearance],
        ['cache_tape_robust_calibration.py','--checkpoint',source,'--scene',a.scene,'--output',scene,'--independent-views'],
        ['train_tape_precision_repair.py','--source',source,'--warm-start',warm,
         '--cache',base/'real_cache.pt','--spatial',base/'spatial.pt',
         '--original-intervals',base/'intervals.json',
         '--expanded-intervals',train/'tape_camera_fix_20260920_v1/intervals.json',
         '--calibration',repair/'calibration_independent.pt',
         '--validation',repair/'validation_a.pt','--validation',repair/'validation_b.pt',
         '--validation',scene,'--appearance',appearance,'--appearance-batch','64',
         '--memory-fraction','.35','--steps',str(a.steps),'--batch','128','--lr','0.00001',
         '--eval-every','500','--retain-mae','--demo-boundary-loss','--scene-margin','2',
         '--hard-boundary-windows','64','--audit-full-recordings','--tail-replay-fraction','.125',
         '--output',a.output/'fit']]
    (a.output/'workflow.json').write_text(json.dumps(dict(
        commands=[[str(x) for x in c] for c in commands],
        scene_use='SELECTION ONLY; no gradients, no action labels; not independent trial success',
        automatic_deployment=False,robot_commands_sent=False),indent=2))
    for command in commands:
        print('STAGE',command[0],flush=True)
        subprocess.run([sys.executable,'-u',str(train/command[0]),*[str(x) for x in command[1:]]],
                       cwd=train,check=True)
    print('OFFLINE PIPELINE FINISHED; NOT A ROBOT SUCCESS RESULT',flush=True)


if __name__=='__main__':main()
