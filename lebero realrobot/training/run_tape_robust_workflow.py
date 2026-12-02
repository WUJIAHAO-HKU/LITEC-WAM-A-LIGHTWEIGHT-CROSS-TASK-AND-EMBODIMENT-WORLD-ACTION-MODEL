"""Bounded two-process offline study; no robot commands or automatic deployment."""
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT=Path('/root/blockdata/SparseRoute-WAM-Paper/lebero realrobot/training')
PY='/root/blockdata/fruit-picking/project/果实采摘VLA/python_envs/py311/bin/python3.11'
BASE='/root/blockdata/SparseRoute-WAM-Paper/results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt'
OLD=ROOT/'tape_in_three_episodes_20260919_v1'
RUN=ROOT/'tape_visual_robustness_20260919_v1'


def main():
    subprocess.run([PY,'-m','unittest','test_tape_robust','test_tape_episodes','test_multitask_wam','-q'],cwd=ROOT,check=True)
    RUN.mkdir(exist_ok=False)
    with (RUN/'augmentation.log').open('x') as log:
        subprocess.run([PY,'tape_visual_augmentation.py','--cache',str(OLD/'real_cache.pt'),'--base',BASE,
            '--data-root',str(ROOT.parent/'data'),'--output',str(RUN/'augmentation.pt')],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    common=[PY,'train_tape_robust.py','--cache',str(OLD/'real_cache.pt'),
            '--augmentation',str(RUN/'augmentation.pt'),'--base',BASE]
    jobs=[]
    # Dedicated all-data candidates are distinct from clean whole-episode development comparisons.
    jobs.append(('all_aug_s0',common+['--augmented','--resume',str(OLD/'full_fit_refined/best.pt'),
        '--steps','24000','--seed','0','--lr','0.0001']))
    for seed in (0,1):
        for held in ('154233','165240','165406'):
            for aug in (False,True):
                name=f"cv_{held}_{'aug' if aug else 'clean'}_s{seed}"
                command=common+['--holdout','trajectory_20260919_'+held,'--steps','12000','--seed',str(seed)]
                if aug:command+=['--augmented']
                jobs.append((name,command))
    jobs.append(('all_aug_s1',common+['--augmented','--resume',str(OLD/'full_fit_refined/best.pt'),
        '--steps','24000','--seed','1','--lr','0.0001']))
    specification={'jobs':[name for name,_ in jobs],'max_concurrent':2,
        'augmentation_variants':32,'validation_camera_variants':6,
        'purpose':'Real-data visual robustness, not success-rate claims',
        'cross_validation':'3 episodes x 2 seeds x clean/augmented; fixed heldout record excluded from training',
        'prior_exposure_note':'These are development cross-validation recordings, already inspected in earlier work; no fresh final test claimed',
        'synthetic_action_labels':False,'physical_execution':False}
    (RUN/'study.json').write_text(json.dumps(specification,indent=2))
    pending=list(jobs);active=[];finished=[];failed=[]
    while pending or active:
        for job in list(active):
            name,proc,log=job
            code=proc.poll()
            if code is not None:
                log.close();active.remove(job)
                result={'name':name,'returncode':code}
                (finished if code==0 else failed).append(result)
                print('FINISHED '+json.dumps(result),flush=True)
        if failed:
            pending.clear()  # Preserve completed work; do not restart or silently continue broken pipeline.
        while pending and len(active)<2 and not failed:
            if shutil.disk_usage(RUN).free<12*1024**3:
                print('WAIT disk reserve below 12 GiB',flush=True);break
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free<3500:
                print('WAIT GPU free memory below 3500 MiB',flush=True);break
            name,command=pending.pop(0)
            log=(RUN/(name+'.log')).open('x')
            proc=subprocess.Popen(command+['--output',str(RUN/name)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            active.append((name,proc,log))
            print('START '+json.dumps({'name':name,'pid':proc.pid}),flush=True)
        snapshot={'active':[{'name':n,'pid':p.pid} for n,p,_ in active],
                  'pending':[n for n,_ in pending],'finished':finished,'failed':failed}
        temporary=RUN/'progress.tmp'
        temporary.write_text(json.dumps(snapshot,indent=2));temporary.replace(RUN/'progress.json')
        if active or pending:time.sleep(10)
    (RUN/'workflow_completed.json').write_text(json.dumps({'finished':finished,'failed':failed,'robot_commands_sent':False},indent=2))
    if failed:raise SystemExit('Offline study stopped after job failure; see logs')
    print('ROBUSTNESS_STUDY_TRAINING_COMPLETE',flush=True)


if __name__=='__main__':main()
