"""Prepare and fit four real demos, preserve source best, audit before deployment."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'data'
CACHE=ROOT/'tape_four_episodes_225720_v1'
RUN=ROOT/'tape_corrective_225720_v1'
STATUS=ROOT/'tape_corrective_225720_status.json'
EPISODE='trajectory_20260919_225720'


def status(state,**kwargs):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state':state,'time_unix':time.time(),'robot_commands_sent':False,
        'automatic_deployment':False,'real_world_success':'NOT EVALUATED',**kwargs},indent=2))
    tmp.replace(STATUS)


def run(script,args,log,state):
    with log.open('x') as f:
        proc=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status(state,pid=proc.pid,log=str(log))
        code=proc.wait()
    if code:raise RuntimeError(f'{script} exited {code}; see {log}')


def main():
    if RUN.exists() or CACHE.exists():raise FileExistsError('New run only; inspect existing run before continuing')
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<7000 or shutil.disk_usage(ROOT).free<10*1024**3:
        raise RuntimeError('Insufficient resources; no other projects changed')
    destination=DATA/EPISODE
    if destination.exists():raise FileExistsError(destination)
    with tarfile.open(DATA/'tape_corrective_225720_training.tar.gz') as archive:
        for member in archive.getmembers():
            target=(DATA/member.name).resolve()
            if destination.resolve() not in (target,*target.parents) or not (member.isfile() or member.isdir()):
                raise ValueError('Archive member outside expected recording or unsupported link')
        archive.extractall(DATA)
    parent=ROOT/'tape_scene_feasible_20260919_v1/best.pt'
    run('prepare_tape_corrective_cache.py',['--recording',destination,
        '--old-cache',ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt',
        '--old-spatial',ROOT/'tape_spatial_maps_20260919.pt',
        '--old-intervals',ROOT/'tape_idle_training_intervals.json',
        '--checkpoint',parent,'--output',CACHE],ROOT/'tape_corrective_225720_prepare.log','preparing_real_four_episode_cache')
    common=['--cache',CACHE/'real_cache.pt','--spatial',CACHE/'spatial.pt',
        '--intervals',CACHE/'intervals.json','--start-fraction',.2,
        '--scene-cache',ROOT/'tape_unlabelled_scene_20260919_v1.pt','--scene-weight',1000,
        '--batch',128,'--eval-every',500]
    smoke=ROOT/'tape_corrective_225720_smoke'
    run('train_tape_spatial.py',common+['--resume',parent,'--warm-start','--steps',2,'--output',smoke],
        ROOT/'tape_corrective_225720_smoke.log','checking_four_episode_training_and_manifest')
    import torch
    checkpoint=torch.load(smoke/'last.pt',map_location='cpu',weights_only=False)
    done=json.loads((smoke/'completed.json').read_text())
    names=[x['recording'] for x in checkpoint['task_manifest']['episodes']]
    if len(names)!=4 or names[-1]!=EPISODE or not done['core_unchanged'] or min(done['sampled_episode_counts'])<=0:
        raise RuntimeError('Four-episode smoke check failed')
    del checkpoint
    run('audit_tape_phase_metrics.py',['--cache',CACHE/'real_cache.pt','--spatial',CACHE/'spatial.pt',
        '--intervals',CACHE/'intervals.json','--checkpoint',parent,'--output',CACHE/'parent_baseline.json'],
        CACHE/'parent_baseline.log','measuring_parent_on_all_four_demonstrations')
    run('train_tape_spatial.py',common+['--resume',parent,'--warm-start','--steps',2000,'--output',RUN],
        ROOT/'tape_corrective_225720_train.log','training_on_four_real_demonstrations')
    run('audit_tape_phase_metrics.py',['--cache',CACHE/'real_cache.pt','--spatial',CACHE/'spatial.pt',
        '--intervals',CACHE/'intervals.json','--checkpoint',parent,'--checkpoint',RUN/'best.pt',
        '--output',RUN/'full_four_episode_comparison.json'],RUN/'full_phase_audit.log','auditing_fit_and_old_skill_retention')
    run('evaluate_tape_saved_start.py',['--scene',ROOT/'tape_async_onsite_recheck_20260919_v2',
        '--checkpoint',parent,'--checkpoint',RUN/'best.pt','--output',RUN/'saved_scene_comparison.json'],
        RUN/'saved_scene_audit.log','diagnosing_previous_scene_without_action_labels')
    status('completed_requires_fresh_readonly_and_supervised_execution',
        warning='Fit diagnostics on demonstrations, not independent task success; no automatic deployment.')


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=str(exc));raise
