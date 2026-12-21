"""Bounded offline repair after verified camera rebind. Never robot deployment.

Retains the original long-running experiment. Real initial frames supply action
labels; corrected live observations supply joint-domain constraints ONLY.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'tape_camera_fix_20260920_v1'
SOURCE = ROOT/'tape_convergence_20260920_v1/deploy_step882500.pt'
SCENE = ROOT/'tape_bound_warm_observations_20260920_a'
CACHE = ROOT/'tape_four_episodes_225720_v1'


def execute(script, args, label):
    with (OUT/(label+'.log')).open('x') as log:
        p = subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'{label} failed ({p.returncode}); inspect log')


def main():
    OUT.mkdir(exist_ok=False)
    if shutil.disk_usage(ROOT).free < 6*1024**3:
        raise RuntimeError('Need 6 GiB disk headroom; original run unaffected')
    binding=json.loads((SCENE/'camera_binding.json').read_text())
    if binding['wrist']['physical_role']!='right_follower_wrist':
        raise ValueError('Use only newly verified physical camera views')
    intervals=json.loads((CACHE/'intervals.json').read_text())
    for ep in intervals['episodes']:
        ep['start_frame_inclusive']=4
    intervals['review']+=' Repair: include original real startup histories from frame 4; no new action labels. Trailing idle exclusions unchanged.'
    (OUT/'intervals.json').write_text(json.dumps(intervals,indent=2))
    execute('cache_tape_unlabelled_scene.py',[
        '--checkpoint',SOURCE,'--scene',SCENE,'--output',OUT/'all_observed_contexts.pt'], 'cache')
    context=torch.load(OUT/'all_observed_contexts.pt',map_location='cpu',weights_only=False)
    if len(context['state'])!=8:
        raise ValueError('Expected eight measured static observation histories')
    for key in ('visual','spatial','state'):
        context[key]=context[key][:4].clone()
    context['provenance']=context['provenance'][:4]
    context['validation_note']='Samples 4-7 are same-session repeated observations, NOT independent trials or success labels.'
    torch.save(context,OUT/'calibration_contexts.pt')
    execute('train_tape_spatial.py',[
        '--cache',CACHE/'real_cache.pt','--spatial',CACHE/'spatial.pt',
        '--intervals',OUT/'intervals.json','--start-fraction',.3,
        '--scene-cache',OUT/'calibration_contexts.pt','--scene-weight',1000,
        '--scene-reduction','peak','--scene-margin-native',.2,
        '--domain-peak-weight',100,'--strict-domain-selection',
        '--spatial-lr',1e-5,'--memory-fraction',.2,'--batch',128,
        '--steps',1500,'--eval-every',250,'--warm-start',
        '--resume',SOURCE,'--output',OUT/'fit'], 'train')
    execute('evaluate_tape_saved_start.py',[
        '--scene',SCENE,'--checkpoint',SOURCE,'--checkpoint',OUT/'fit/best.pt',
        '--checkpoint',OUT/'fit/last.pt','--output',OUT/'scene_comparison.json'], 'scene_audit')
    execute('audit_tape_phase_metrics.py',[
        '--cache',CACHE/'real_cache.pt','--spatial',CACHE/'spatial.pt',
        '--intervals',OUT/'intervals.json','--checkpoint',SOURCE,
        '--checkpoint',OUT/'fit/best.pt','--output',OUT/'phase_comparison.json'], 'phase_audit')
    done=json.loads((OUT/'fit/completed.json').read_text())
    (OUT/'result.json').write_text(json.dumps({'state':'offline_pilot_complete_requires_review',
        'core_unchanged':done['core_unchanged'],'motor_commands_sent':False,
        'automatic_deployment':False,'physical_success':'NOT EVALUATED',
        'original_run_interrupted':False},indent=2))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if OUT.exists():
            (OUT/'failure.json').write_text(json.dumps({'error':str(exc),'robot_commands_sent':False},indent=2))
        raise
