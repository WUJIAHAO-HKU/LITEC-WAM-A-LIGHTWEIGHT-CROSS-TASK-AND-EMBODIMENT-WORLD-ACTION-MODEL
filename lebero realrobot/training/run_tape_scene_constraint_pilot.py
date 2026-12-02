"""Bounded real-demo fitting + unlabelled domain calibration, never auto-deploy."""
import json
import subprocess
import sys
import time
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_scene_feasible_20260919_v1'
STATUS=ROOT/'tape_scene_feasible_status.json'


def status(state,**fields):
    temp=STATUS.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(state=state,time_unix=time.time(),robot_commands_sent=False,
        automatic_deployment=False,real_world_success='NOT EVALUATED',**fields),indent=2))
    temp.replace(STATUS)


def execute(script,args,log,state):
    with log.open('x') as output:
        proc=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
        status(state,pid=proc.pid,log=str(log))
        code=proc.wait()
    if code:raise RuntimeError(f'{script} exited {code}; see {log}')


def main():
    if RUN.exists():raise FileExistsError(RUN)
    parent=ROOT/'tape_appearance_spatial_20260919_v1'
    done=json.loads((parent/'completed.json').read_text())
    smoke=json.loads((ROOT/'tape_scene_constraint_smoke_v1/completed.json').read_text())
    if not done['core_unchanged'] or done['step']!=16000 or not smoke['core_unchanged'] or smoke['step']!=2:
        raise ValueError('Preceding run/smoke did not finish as expected')
    deadline=time.monotonic()+6*3600
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free>=6000 and shutil.disk_usage(ROOT).free>=8*1024**3:break
        status('waiting_for_resources',gpu_free_mib=free)
        if time.monotonic()>deadline:raise TimeoutError('No resource availability; other projects unchanged')
        time.sleep(30)
    cache=ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'
    spatial=ROOT/'tape_spatial_maps_20260919.pt'
    execute('train_tape_spatial.py',['--cache',cache,'--spatial',spatial,
        '--appearance',ROOT/'tape_appearance_maps_20260919_v1.pt',
        '--intervals',ROOT/'tape_idle_training_intervals.json','--start-fraction',.2,
        '--scene-cache',ROOT/'tape_unlabelled_scene_20260919_v1.pt','--scene-weight',1000,
        '--resume',parent/'best.pt','--warm-start','--output',RUN,
        '--steps',4000,'--batch',128,'--eval-every',500],ROOT/(RUN.name+'.log'),'training')
    execute('audit_tape_phase_metrics.py',['--cache',cache,'--spatial',spatial,
        '--checkpoint',ROOT/'tape_precision_20260919_v1/best.pt',
        '--checkpoint',parent/'best.pt','--checkpoint',RUN/'best.pt',
        '--output',RUN/'full_untrimmed_phase_comparison.json'],
        RUN/'phase_audit.log','full_demonstration_phase_diagnostic')
    for name in ('tape_precision_live_shadow_c','tape_live_shadow_20260919_a'):
        execute('evaluate_tape_saved_start.py',['--scene',ROOT/name,'--checkpoint',RUN/'best.pt',
            '--output',RUN/(name+'_calibration_check.json')],RUN/(name+'_calibration_check.log'),
            'seen_calibration_input_check_NOT_independent_validation')
    status('completed_requires_FRESH_readonly_observations_and_phase_review',
        warning='Saved scenes participated in label-free domain calibration. Small/bounded motion is not task success.')


if __name__=='__main__':
    try:main()
    except Exception as e:status('failed',error=repr(e));raise
