"""Paired clean/augmentation trial with resume equivalence and full phase audit."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'tape_balanced_augmentation_20260919_v1'
STATUS=ROOT/'tape_balanced_augmentation_status.json'


def status(state,**kw):
    tmp=STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state':state,'time_unix':time.time(),
        'robot_commands_sent':False,'automatic_deployment':False,'real_world_success':'NOT EVALUATED',**kw},indent=2))
    tmp.replace(STATUS)


def run(script,args,log,state):
    with log.open('x') as out:
        process=subprocess.Popen([sys.executable,str(ROOT/script),*map(str,args)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        status(state,pid=process.pid,log=str(log))
        code=process.wait()
    if code:raise RuntimeError(f'{script} exited {code}; see {log}')


def main():
    if RUN.exists():raise FileExistsError(RUN)
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<7000 or shutil.disk_usage(ROOT).free<8*1024**3:
        raise RuntimeError('Insufficient resources; other projects are unchanged')
    parent=ROOT/'tape_scene_feasible_20260919_v1'
    cache=ROOT/'tape_in_three_episodes_20260919_v1/real_cache.pt'
    spatial=ROOT/'tape_spatial_maps_20260919.pt'
    common=['--cache',cache,'--spatial',spatial,'--appearance',ROOT/'tape_camera_shift_maps_20260919_v1.pt',
            '--intervals',ROOT/'tape_idle_training_intervals.json','--start-fraction',.2,
            '--scene-cache',ROOT/'tape_unlabelled_scene_20260919_v1.pt','--scene-weight',1000,
            '--balanced-augmentation','--batch',128,'--eval-every',500]
    smoke=ROOT/'tape_balanced_smoke_v1'
    resumed=ROOT/'tape_balanced_resume_smoke_v1'
    direct=ROOT/'tape_balanced_direct_smoke_v1'
    for output,steps,source,warm,state in [
        (smoke,2,parent/'best.pt',True,'smoke_two_steps'),
        (resumed,4,smoke/'last.pt',False,'smoke_exact_resume'),
        (direct,4,parent/'best.pt',True,'smoke_uninterrupted_reference')]:
        run('train_tape_spatial.py',common+['--resume',source,'--output',output,'--steps',steps]+(['--warm-start'] if warm else []),
            ROOT/(output.name+'.log'),state)
        check=json.loads((output/'completed.json').read_text())
        if check['step']!=steps or not check['core_unchanged']:raise RuntimeError('Frozen-core smoke failure')
    import torch
    a=torch.load(resumed/'last.pt',map_location='cpu',weights_only=False)
    b=torch.load(direct/'last.pt',map_location='cpu',weights_only=False)
    maximum=max(float((a['model'][k]-v).abs().max()) for k,v in b['model'].items())
    (ROOT/'tape_balanced_resume_equivalence.json').write_text(json.dumps({'max_weight_difference':maximum,
        'comparison':'2+2 resumed vs 4 uninterrupted updates','robot_commands_sent':False},indent=2))
    if maximum>1e-6:raise RuntimeError(f'Resume changed trajectory: {maximum}')
    del a,b
    run('train_tape_spatial.py',common+['--resume',parent/'best.pt','--warm-start','--steps',2000,'--output',RUN],
        ROOT/(RUN.name+'.log'),'training')
    run('audit_tape_phase_metrics.py',['--cache',cache,'--spatial',spatial,
        '--checkpoint',parent/'best.pt','--checkpoint',ROOT/'tape_camera_shift_20260919_v1/best.pt',
        '--checkpoint',RUN/'best.pt','--output',RUN/'full_untrimmed_phase_comparison.json'],
        RUN/'phase_audit.log','auditing_all_original_frames')
    run('diagnose_tape_closedloop_inputs.py',['--checkpoint',RUN/'best.pt',
        '--trial',ROOT.parent/'data/tape_model_closedloop_qualification_20260919_c',
        '--recordings',ROOT.parent/'data','--output',RUN/'recorded_closedloop_input_diagnosis.json'],
        RUN/'recorded_trial_diagnosis.log','diagnosing_recorded_failed_trial_NOT_true_action_labels')
    status('completed_requires_comparison_and_fresh_readonly_review',
           warning='No automatic deployment. Original actions/world targets preserved. Actual task success unverified.')


if __name__=='__main__':
    try:main()
    except Exception as exc:status('failed',error=str(exc));raise
