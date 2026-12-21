"""Offline-only resource-gated appearance pilot; never deploy or command robots."""
import json
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_appearance_spatial_20260919_v1'
STATUS=ROOT/'tape_appearance_pilot_status.json'
CACHE=ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'
SPATIAL=ROOT/'tape_spatial_maps_20260919.pt'
APPEARANCE=ROOT/'tape_appearance_maps_20260919_v1.pt'
PARENT=ROOT/'tape_precision_20260919_v1/best.pt'


def update(state,**fields):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(state=state,timestamp_unix=time.time(),
        robot_commands_sent=False,automatic_deployment=False,**fields),indent=2))
    tmp.replace(STATUS)


def run(script,args,log,state):
    original=log;attempt=1
    while log.exists():
        attempt+=1;log=original.with_name(original.stem+f'_attempt{attempt}'+original.suffix)
    with log.open('x') as out:
        proc=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,
            stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        update(state,pid=proc.pid,log=str(log))
        code=proc.wait()
    if code: raise RuntimeError(f'{script}: exit {code}; inspect {log}')


def main():
    global RUN,STATUS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--active-intervals',action='store_true')
    args=p.parse_args()
    intervals=ROOT/'tape_idle_training_intervals.json'
    if args.active_intervals:
        RUN=ROOT/'tape_active_spatial_20260919_v1'
        STATUS=ROOT/'tape_active_pilot_status.json'
    if RUN.exists(): raise FileExistsError(RUN)
    deadline=time.monotonic()+6*3600
    while True:
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
        if free>=6000 and shutil.disk_usage(ROOT).free>=10*1024**3: break
        update('waiting_for_resources',gpu_free_mib=free)
        if time.monotonic()>deadline: raise TimeoutError('Other projects left running')
        time.sleep(30)
    if not APPEARANCE.exists():
        run('cache_tape_appearance.py',['--cache',CACHE,'--checkpoint',PARENT,
            '--data-root',ROOT.parent/'data','--output',APPEARANCE],
            ROOT/'tape_appearance_cache_v1.log','caching_real_appearance_variants')
    extra=['--intervals',intervals] if args.active_intervals else []
    run('test_tape_appearance.py',extra,ROOT/(RUN.name+'_tests.log'),'testing_data_alignment')
    run('train_tape_spatial.py',['--cache',CACHE,'--spatial',SPATIAL,'--appearance',APPEARANCE,
        '--start-fraction',.2,'--resume',PARENT,'--output',RUN,'--steps',8000 if args.active_intervals else 16000,
        '--batch',128,'--eval-every',1000,*extra],ROOT/(RUN.name+'.log'),'training')
    for name in ('tape_precision_live_shadow_c','tape_live_shadow_20260919_a'):
        run('evaluate_tape_saved_start.py',['--scene',ROOT/name,'--checkpoint',PARENT,
            '--checkpoint',RUN/'best.pt','--checkpoint',RUN/'last.pt','--output',RUN/(name+'_comparison.json')],
            RUN/(name+'_comparison.log'),'saved_observation_diagnostic')
    run('audit_tape_phase_metrics.py',['--cache',CACHE,'--spatial',SPATIAL,
        '--checkpoint',PARENT,'--checkpoint',RUN/'best.pt','--checkpoint',RUN/'last.pt',
        '--output',RUN/'full_untrimmed_phase_comparison.json'],
        RUN/'full_untrimmed_phase_comparison.log','full_demonstration_phase_diagnostic')
    update('pilot_complete_requires_review',real_world_success='NOT EVALUATED')


if __name__=='__main__':
    try: main()
    except Exception as e:
        update('failed',error=repr(e));raise
