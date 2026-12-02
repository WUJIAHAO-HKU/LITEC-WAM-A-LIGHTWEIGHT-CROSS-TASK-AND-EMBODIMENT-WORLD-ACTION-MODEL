"""Peak boundary training on real demos plus explicitly labelled scene calibration."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_boundary_refine_225720_v1'
STATUS=ROOT/'tape_boundary_refine_225720_status.json'
SCENE=ROOT/'tape_boundary_scenes_225720_v1.pt'


def status(state,**kwargs):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state':state,'time_unix':time.time(),'robot_commands_sent':False,
        'automatic_deployment':False,'real_world_success':'NOT EVALUATED',**kwargs},indent=2))
    tmp.replace(STATUS)


def run(script,args,log,state):
    with log.open('x') as out:
        proc=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        status(state,pid=proc.pid,log=str(log))
        code=proc.wait()
    if code:raise RuntimeError(f'{script} returned {code}; see {log}')


def main():
    if RUN.exists() or SCENE.exists():raise FileExistsError('Inspect existing boundary run before restarting')
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    # Trainer caps its CUDA allocator at 20% (~4.9 GiB on this 24-GiB GPU).
    # Require additional headroom for the CUDA context and other allocations.
    if free<6000 or shutil.disk_usage(ROOT).free<10*1024**3:
        raise RuntimeError('Insufficient resources; no other jobs stopped')
    parent=ROOT/'tape_corrective_225720_v1/best.pt'
    run('cache_tape_unlabelled_scene.py',['--checkpoint',parent,
        '--scene',ROOT/'tape_precision_live_shadow_c','--scene',ROOT/'tape_live_shadow_20260919_a',
        '--scene',ROOT/'tape_async_onsite_recheck_20260919_v2','--output',SCENE],
        ROOT/'tape_boundary_scenes_225720.log','preparing_joint_domain_calibration_without_action_labels')
    cache=ROOT/'tape_four_episodes_225720_v1'
    common=['--cache',cache/'real_cache.pt','--spatial',cache/'spatial.pt',
        '--intervals',cache/'intervals.json','--start-fraction',.2,
        '--scene-cache',SCENE,'--scene-weight',1000,'--scene-reduction','peak',
        '--scene-margin-native',.2,'--domain-peak-weight',100,
        '--strict-domain-selection','--spatial-lr',3e-5,'--memory-fraction',.20,
        '--batch',128,'--eval-every',500]
    smoke=ROOT/'tape_boundary_smoke_v1';resumed=ROOT/'tape_boundary_smoke_resumed_v1';direct=ROOT/'tape_boundary_smoke_direct_v1'
    for output,steps,source,warm in [(smoke,2,parent,True),(resumed,4,smoke/'last.pt',False),(direct,4,parent,True)]:
        run('train_tape_spatial.py',common+['--resume',source,'--output',output,'--steps',steps]+(['--warm-start'] if warm else []),
            ROOT/(output.name+'.log'),'checking_peak_objective_and_exact_resume')
        d=json.loads((output/'completed.json').read_text())
        if not d['core_unchanged'] or min(d['sampled_episode_counts'])<=0:raise RuntimeError('Smoke invariant failed')
    import torch
    a=torch.load(resumed/'last.pt',map_location='cpu',weights_only=False)
    b=torch.load(direct/'last.pt',map_location='cpu',weights_only=False)
    difference=max(float((a['model'][k]-v).abs().max()) for k,v in b['model'].items())
    (ROOT/'tape_boundary_resume_check.json').write_text(json.dumps({'maximum_weight_difference':difference,'comparison':'2+2 resumed vs 4 direct','robot_commands_sent':False},indent=2))
    del a,b
    if difference>1e-6:raise RuntimeError('Resume mismatch')
    run('train_tape_spatial.py',common+['--resume',parent,'--warm-start','--steps',6000,'--output',RUN],
        ROOT/'tape_boundary_refine_225720_train.log','training_four_demos_and_peak_boundary_constraints')
    run('audit_tape_phase_metrics.py',['--cache',cache/'real_cache.pt','--spatial',cache/'spatial.pt',
        '--intervals',cache/'intervals.json','--checkpoint',ROOT/'tape_scene_feasible_20260919_v1/best.pt',
        '--checkpoint',parent,'--checkpoint',RUN/'best.pt','--output',RUN/'full_four_episode_comparison.json'],
        RUN/'phase_audit.log','auditing_raw_predictions_and_old_demo_retention')
    run('evaluate_tape_saved_start.py',['--scene',ROOT/'tape_async_onsite_recheck_20260919_v2',
        '--checkpoint',parent,'--checkpoint',RUN/'best.pt','--output',RUN/'seen_calibration_comparison.json'],
        RUN/'seen_calibration_audit.log','checking_SEEN_calibration_NOT_independent_success')
    status('completed_requires_fresh_readonly_review',
        warning='Saved scene is now domain calibration data. No new task-action labels, no automatic deployment, no success claim.')


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=str(exc));raise
