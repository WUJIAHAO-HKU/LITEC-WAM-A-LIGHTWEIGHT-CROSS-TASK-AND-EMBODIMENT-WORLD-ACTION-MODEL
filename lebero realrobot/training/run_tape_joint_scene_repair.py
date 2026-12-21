"""Joint camera training and explicitly labelled unlabelled-scene calibration.

The old failure scene becomes calibration data. A NEW live scene is required
before any deployment. Zero boundary error is never a grasp-success label.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=a.root/'training'
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir()
    old=r/'tape_precision_repair_20260920_v1';b=r/'tape_four_episodes_225720_v1'
    visual=r/'tape_visual_generalization_20260920_v1'
    scene=torch.load(visual/'lit_scene_SELECTION_ONLY.pt',map_location='cpu',weights_only=False)
    if scene['has_action_labels'] is not False or any(k in scene for k in ('actions','target_actions','future')):
        raise ValueError('Live scene must not contain invented action labels')
    for item in scene['provenance']:
        item['purpose']='TRAINING calibration: raw-domain feasibility only; NOT validation or success'
    scene.update(scenes_are_held_out=False,purpose='Explicit conversion of old failure scene to calibration inputs',
                 requires_new_live_validation=True,has_action_labels=False)
    calibration=a.output/'lit_scene_CALIBRATION_NOT_TEST.pt';torch.save(scene,calibration)
    (a.output/'scope.json').write_text(json.dumps(dict(
        live_scene_used_for_training=True,action_labels_in_live_scene=False,
        selection='Six held-combination transforms of real demos; NOT new real-world trials',
        requires_new_live_validation=True,automatic_deployment=False,robot_commands_sent=False),indent=2))
    source=old/'candidate_full_precision_step1000.pt'
    command=['train_tape_precision_repair.py','--source',source,
        '--warm-start',r/'tape_response_protected_repair_20260920_v1/fit/last.pt',
        '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt',
        '--original-intervals',b/'intervals.json','--expanded-intervals',r/'tape_camera_fix_20260920_v1/intervals.json',
        '--calibration',calibration,'--validation',old/'validation_a.pt','--validation',old/'validation_b.pt',
        '--appearance',visual/'independent_views.pt','--appearance-batch','64','--memory-fraction','.35',
        '--steps','4000','--batch','128','--lr','0.00005','--eval-every','250',
        '--retain-mae','--demo-boundary-loss','--scene-margin','.2','--hard-boundary-windows','64',
        '--audit-full-recordings','--tail-replay-fraction','.125','--branch-isolated-augmentation',
        '--protect-clean-responses','--response-update-radius','1.0','--joint-camera-augmentation',
        '--protect-scene',old/'calibration_independent.pt','--protect-scene',old/'validation_a.pt',
        '--protect-scene',old/'validation_b.pt','--output',a.output/'fit']
    def run(c):subprocess.run([sys.executable,'-u',str(r/c[0]),*[str(x) for x in c[1:]]],cwd=r,check=True)
    run(command)
    run(['audit_tape_protected_outputs.py','--base',source,'--candidate',a.output/'fit/last.pt',
         '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt','--output',a.output/'final_clean_output_audit.json'])
    run(['audit_tape_visual_branches.py','--base',source,'--robust',a.output/'fit/last.pt',
         '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt','--appearance',visual/'independent_views.pt',
         '--output',a.output/'final_branch_audit.json'])
    print('OFFLINE COMPLETE; FRESH READ-ONLY LIVE VALIDATION STILL REQUIRED; NO ROBOT COMMANDS',flush=True)


if __name__=='__main__':main()
