"""Persistent offline fitting until observed plateau; never automatic robot execution."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_convergence_20260920_v1'
STATUS=ROOT/'tape_convergence_20260920_status.json'


def status(state,**kwargs):
    p=STATUS.with_suffix('.tmp')
    p.write_text(json.dumps({'state':state,'time_unix':time.time(),'robot_commands_sent':False,
        'automatic_deployment':False,'real_world_success':'NOT EVALUATED',**kwargs},indent=2))
    p.replace(STATUS)


def execute(script,args,log,state):
    with log.open('x') as out:
        p=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        status(state,pid=p.pid,log=str(log))
        code=p.wait()
    if code:raise RuntimeError(f'{script} returned {code}; see {log}')


def main():
    if RUN.exists():raise FileExistsError('Do not restart an existing convergence run')
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if shutil.disk_usage(ROOT).free<6*1024**3:raise RuntimeError('Insufficient disk, not convergence')
        if free>=6000:break
        status('waiting_for_gpu_headroom',gpu_free_mib=free)
        time.sleep(30)
    cache=ROOT/'tape_four_episodes_225720_v1'
    parent=ROOT/'tape_boundary_refine_225720_v1/best.pt'
    execute('train_tape_spatial.py',['--cache',cache/'real_cache.pt','--spatial',cache/'spatial.pt',
        '--intervals',cache/'intervals.json','--start-fraction',.2,
        '--scene-cache',ROOT/'tape_boundary_scenes_225720_v1.pt','--scene-weight',1000,
        '--scene-reduction','peak','--scene-margin-native',.2,'--domain-peak-weight',100,
        '--strict-domain-selection','--spatial-lr',3e-5,'--memory-fraction',.20,
        '--batch',128,'--eval-every',500,'--resume',parent,'--output',RUN,
        '--until-converged','--convergence-window',8],ROOT/'tape_convergence_20260920_train.log',
        'training_until_all_episode_fit_metrics_plateau')
    done=json.loads((RUN/'completed.json').read_text())
    if done['stop_reason']!='demonstrated_fit_converged':
        status('stopped_without_convergence',details=done);return
    if not done['core_unchanged']:raise RuntimeError('Frozen shared core invariant failed')
    execute('audit_tape_phase_metrics.py',['--cache',cache/'real_cache.pt','--spatial',cache/'spatial.pt',
        '--intervals',cache/'intervals.json','--checkpoint',parent,'--checkpoint',RUN/'best.pt',
        '--checkpoint',RUN/'best_fit.pt','--checkpoint',RUN/'last.pt','--output',RUN/'full_phase_comparison.json'],
        RUN/'phase_audit.log','auditing_converged_fitting_NOT_task_success')
    execute('evaluate_tape_saved_start.py',['--scene',ROOT/'tape_async_onsite_recheck_20260919_v2',
        '--checkpoint',RUN/'best.pt','--checkpoint',RUN/'best_fit.pt',
        '--output',RUN/'seen_calibration_comparison.json'],RUN/'seen_calibration.log',
        'auditing_seen_boundary_calibration_NOT_independent_validation')
    status('demonstrated_fit_converged_requires_review',
        warning='Fitting plateau does not imply zero boundary errors, generalization, or physical success. No automatic deployment.')


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed_not_converged',error=str(exc));raise
