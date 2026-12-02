"""Summarize paired development folds; never invent closed-loop success or promote weights."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--wait-for-pid',type=int)
    args=p.parse_args()
    completed=args.run/'workflow_completed.json'
    deadline=time.monotonic()+6*3600
    while args.wait_for_pid and not completed.exists():
        try:os.kill(args.wait_for_pid,0)
        except ProcessLookupError:raise RuntimeError('Study supervisor exited without completion; inspect existing logs, do not restart blindly')
        if time.monotonic()>deadline:raise RuntimeError('Summary wait expired; training was not stopped or restarted')
        time.sleep(10)
    if not completed.exists():raise RuntimeError('Study is still incomplete')
    if json.loads(completed.read_text())['failed']:raise RuntimeError('Study contains failed jobs')
    pairs=[]
    world_checks=[]
    for seed in (0,1):
        for held in ('154233','165240','165406'):
            clean=json.loads((args.run/f'cv_{held}_clean_s{seed}/completed.json').read_text())
            aug=json.loads((args.run/f'cv_{held}_aug_s{seed}/completed.json').read_text())
            row={'seed':seed,'heldout':held}
            for method,result in [('clean',clean),('augmented',aug)]:
                row[method]={'raw':result['heldout_raw']['macro'],
                             'visual_changes':result['heldout_visual_changes']['macro'],
                             'selected_step':result['selected_step']}
            pairs.append(row)
            for group in aug['heldout_raw']['groups'].values():
                perview=np.array(group['world_mse_per_view'])
                static=np.array(group['persistence_mse_per_view'])
                world_checks.append({'seed':seed,'heldout':held,'world_mse_per_view':perview.tolist(),
                    'persistence_mse_per_view':static.tolist(),
                    'both_views_improve_10percent':bool(np.all(perview<.9*static)),
                    'state_beats_command_baseline':group['next_state_mae']<group['command_state_baseline_mae']})
    summary={}
    for method in ('clean','augmented'):
        summary[method]={}
        for scope in ('raw','visual_changes'):
            summary[method][scope]={key:float(np.mean([r[method][scope][key] for r in pairs]))
                for key in ('action_mae','first_mae','gripper_mae','first_p95','worst_action_mae')}
    improves=summary['augmented']['raw']['action_mae']<summary['clean']['raw']['action_mae']
    transforms_improve=summary['augmented']['visual_changes']['action_mae']<summary['clean']['visual_changes']['action_mae']
    no_large_fold_regression=all(r['augmented']['raw']['action_mae']<=1.1*r['clean']['raw']['action_mae'] for r in pairs)
    world_gate=all(x['both_views_improve_10percent'] and x['state_beats_command_baseline'] for x in world_checks)
    full={}
    for seed in (0,1):
        name=f'all_aug_s{seed}'
        result=json.loads((args.run/name/'completed.json').read_text())
        full[name]={'train_raw':result['train_raw'],'selection_score':result['best_score'],'selected_step':result['selected_step']}
    result={'scope':'Development cross-validation on three known demonstrations; seeds/folds are not six independent real-world trials',
            'paired_folds':pairs,'mean_metrics':summary,'world_gate_details':world_checks,'all_data_candidates':full,
            'augmentation_improves_raw':improves,'augmentation_improves_visual_changes':transforms_improve,
            'no_fold_regression_over_10percent':no_large_fold_regression,
            'eligible_for_synthetic_pilot':bool(improves and transforms_improve and no_large_fold_regression and world_gate),
            'gate_note':'Conservative engineering admission criterion only, not proof of physical validity or success. Passing permits a separately tested synthetic pilot, not automatic training/deployment.',
            'synthetic_trajectories_generated':0,'robot_commands_sent':False,'real_world_success':'NOT EVALUATED'}
    (args.run/'study_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('paired_folds','world_gate_details','all_data_candidates')}),flush=True)


if __name__=='__main__':main()
