"""Counterfactual cache admission on recorded states; not closed-loop success."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tape_action_chunk import ActionPrefix
from tape_direct_control import DirectModelGoalGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    events = [json.loads(s) for s in (args.run/'control.jsonl').read_text().splitlines()]
    predictions = {x['response']['alignment']['action_anchor']: x for x in events if x['event']=='prediction'}
    comparisons = {x['frame']: x for x in events if x['event']=='action_comparison'}
    profile = json.loads((root/'probe_output/teleop_direct_execution_profile_20260921.json').read_text())
    config = json.loads((root/'config.json').read_text())
    limits = np.array(profile['goal_step_limit'])
    cases = []
    for row in events:
        if row['event'] != 'prefix_consistency_review':
            continue
        p = ActionPrefix(2)
        p.actions = np.array(predictions[row['old_action_anchor']]['response']['raw_actions'])
        p.anchor, p.index = row['old_action_anchor'], row['cached_slot']
        fresh = np.array(predictions[row['fresh_action_anchor']]['response']['raw_actions'])
        comp = comparisons[row['frame']]
        previous, q = np.array(comp['previous_sent_goal']), np.array(comp['measured_before_command'])
        old = p.review(fresh,row['fresh_action_anchor'],previous,limits,measured=q)
        if old['replace_prefix'] != row['replace_prefix'] or old['reversal_joint_indices'] != row['reversal_joint_indices']:
            raise ValueError('Original decision could not be reproduced')
        new = p.review(fresh,row['fresh_action_anchor'],previous,limits,measured=q,fresh_grippers=True)
        body_error = None
        if not new['replace_prefix']:
            candidate = p.actions[np.minimum(np.arange(8)+p.index,7)].copy()
            candidate[:,[5,11]] = fresh[:,[5,11]]
            guard = DirectModelGoalGuard(profile['initial_reference'],config['autonomous_gripper'],profile)
            guard.last, guard.committed = previous, True
            try:
                guard.check_body_proposal(fresh,q)
                guard.check_body_proposal(candidate,q)
            except ValueError as exc:
                body_error = str(exc)
        cases.append(dict(frame=row['frame'],old_reject=old['replace_prefix'],
                          new_reject=new['replace_prefix'],body_guard_error=body_error,
                          reasons=new['reasons']))
    # Verify actual recorded fields, not an assumption that a[t] means q[t].
    demos=[]
    for item in profile['sources']:
        path=root/'recordings'/item['recording']/'trajectory.jsonl'
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        joints=('shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper')
        q=np.array([[r['follower_actual'][s][j] for s in ('left','right') for j in joints] for r in rows])
        a=np.array([[r['follower_goal'][s][j] for s in ('left','right') for j in joints] for r in rows])
        times=np.array([r['t'] for r in rows])
        demos.append(dict(recording=item['recording'],frames=len(rows),
                          median_period_s=float(np.median(np.diff(times))),
                          action_minus_state_mae=float(abs(a-q).mean()),
                          fraction_rows_goal_not_equal_state=float((abs(a-q).max(1)>1e-5).mean()),
                          per_command_timestamps_present=all('follower_read_completed_monotonic' in r for r in rows)))
    result=dict(scope='Fixed recorded inputs only; no timing replay, no new physical states, no task-success claim',
                robot_commands_sent=False,decisions=len(cases),
                original_rejected=sum(c['old_reject'] for c in cases),
                revised_rejected=sum(c['new_reject'] for c in cases),
                recovered_cache_choices=sum(c['old_reject'] and not c['new_reject'] and not c['body_guard_error'] for c in cases),
                body_guard_failures=dict(Counter(c['body_guard_error'] for c in cases if c['body_guard_error'])),
                label_audit=demos, label_scope='Loader uses follower_goal[t:t+8], NOT follower_actual. Old recordings may lack per-command timestamps.',
                cases=cases)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2))


if __name__ == '__main__': main()
