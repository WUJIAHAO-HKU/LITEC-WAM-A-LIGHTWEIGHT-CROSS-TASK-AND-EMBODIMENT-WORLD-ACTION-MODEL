"""Offline branch-isolated visual repair followed by the matched diagnostic audit."""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hard-response-protection',action='store_true')
    a=p.parse_args();r=a.root/'training'
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir()
    b=r/'tape_four_episodes_225720_v1';old=r/'tape_precision_repair_20260920_v1'
    visual=r/'tape_visual_generalization_20260920_v1'
    source=old/'candidate_full_precision_step1000.pt'
    appearance=visual/'independent_views.pt'
    command=['train_tape_precision_repair.py','--source',source,
        '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt',
        '--original-intervals',b/'intervals.json',
        '--expanded-intervals',r/'tape_camera_fix_20260920_v1/intervals.json',
        '--calibration',old/'calibration_independent.pt',
        '--validation',old/'validation_a.pt','--validation',old/'validation_b.pt',
        '--validation',visual/'lit_scene_SELECTION_ONLY.pt',
        '--appearance',appearance,'--appearance-batch','64','--memory-fraction','.35',
        '--steps','8000','--batch','128','--lr','0.00005' if a.hard_response_protection else '0.00001','--eval-every','500',
        '--retain-mae','--demo-boundary-loss','--scene-margin','2',
        '--hard-boundary-windows','64','--audit-full-recordings','--tail-replay-fraction','.125',
        '--branch-isolated-augmentation',
        '--output',a.output/'fit']
    if a.hard_response_protection:
        command+=['--protect-clean-responses','--protect-scene',old/'calibration_independent.pt',
                  '--protect-scene',old/'validation_a.pt','--protect-scene',old/'validation_b.pt']
    else:command+=['--view-retention-weight','50','--project-adam-step']
    def run(c):
        subprocess.run([sys.executable,'-u',str(r/c[0]),*[str(x) for x in c[1:]]],cwd=r,check=True)
    run(command)
    if a.hard_response_protection:
        run(['audit_tape_protected_outputs.py','--base',source,'--candidate',a.output/'fit/last.pt',
             '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt','--output',a.output/'final_clean_output_audit.json'])
    run(['audit_tape_visual_branches.py','--base',source,'--robust',a.output/'fit/last.pt',
         '--cache',b/'real_cache.pt','--spatial',b/'spatial.pt','--appearance',appearance,
         '--output',a.output/'final_branch_audit.json'])
    print('OFFLINE BRANCH REPAIR FINISHED; NO DEPLOYMENT OR ROBOT COMMANDS',flush=True)


if __name__=='__main__':main()
