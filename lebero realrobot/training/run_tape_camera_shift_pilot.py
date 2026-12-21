"""Bounded label-preserving augmentation study; never deploys or accesses robots."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_camera_shift_20260919_v1'
STATUS=ROOT/'tape_camera_shift_status.json'


def status(state,**kw):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state':state,'time_unix':time.time(),
        'robot_commands_sent':False,'automatic_deployment':False,'real_world_success':'NOT EVALUATED',**kw},indent=2))
    tmp.replace(STATUS)


def run(script,args,log,state):
    with log.open('x') as out:
        proc=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        status(state,pid=proc.pid,log=str(log))
        code=proc.wait()
    if code:raise RuntimeError(f'{script} exited {code}; see {log}')


def main():
    if RUN.exists():raise FileExistsError(RUN)
    parent=ROOT/'tape_scene_feasible_20260919_v1'
    completed=json.loads((parent/'completed.json').read_text())
    if not completed['core_unchanged'] or completed['best_step']!=3000:
        raise ValueError('Unexpected frozen-core parent')
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<7000 or shutil.disk_usage(ROOT).free<8*1024**3:
        raise RuntimeError('Insufficient free resources; no other project will be stopped')
    cache=ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'
    spatial=ROOT/'tape_spatial_maps_20260919.pt'
    appearance=ROOT/'tape_camera_shift_maps_20260919_v1.pt'
    intervals=ROOT/'tape_idle_training_intervals.json'
    run('cache_tape_camera_shift.py',['--cache',cache,'--appearance',ROOT/'tape_appearance_maps_20260919_v1.pt',
        '--checkpoint',parent/'best.pt','--data-root',ROOT.parent/'data','--output',appearance],
        ROOT/'tape_camera_shift_cache_v1.log','caching_label_preserving_shifts')
    run('test_tape_appearance.py',['--intervals',intervals,'--appearance',appearance],
        ROOT/'tape_camera_shift_alignment_v1.log','checking_original_labels_temporal_alignment_frozen_core')
    common=['--cache',cache,'--spatial',spatial,'--appearance',appearance,'--intervals',intervals,
            '--start-fraction',.2,'--scene-cache',ROOT/'tape_unlabelled_scene_20260919_v1.pt',
            '--scene-weight',1000,'--resume',parent/'best.pt','--warm-start','--batch',128,'--eval-every',500]
    smoke=ROOT/'tape_camera_shift_smoke_v1'
    run('train_tape_spatial.py',common+['--steps',2,'--output',smoke],
        ROOT/'tape_camera_shift_smoke_v1.log','two_step_objective_smoke')
    check=json.loads((smoke/'completed.json').read_text())
    if not check['core_unchanged'] or check['step']!=2:raise RuntimeError('Smoke failed')
    run('train_tape_spatial.py',common+['--steps',2000,'--output',RUN],
        ROOT/'tape_camera_shift_20260919_v1.log','training')
    run('audit_tape_phase_metrics.py',['--cache',cache,'--spatial',spatial,
        '--checkpoint',ROOT/'tape_precision_20260919_v1/best.pt','--checkpoint',parent/'best.pt',
        '--checkpoint',RUN/'best.pt','--output',RUN/'full_untrimmed_phase_comparison.json'],
        RUN/'phase_audit.log','auditing_all_original_frames')
    status('completed_requires_offline_failed_trial_comparison_and_fresh_readonly_review',
        warning='Augmented-demo fit is NOT autonomous success. No deployment has occurred.')


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=str(exc));raise
