"""Re-evaluate recorded cache decisions, NOT a simulated or physical rollout."""
import argparse,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tape_action_chunk import ActionPrefix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    events=[json.loads(s) for s in (args.run/'control.jsonl').read_text().splitlines()]
    predictions={x['response']['alignment']['action_anchor']:x for x in events if x['event']=='prediction'}
    comparisons={x['frame']:x for x in events if x['event']=='action_comparison'}
    limits=np.array(json.loads(Path('probe_output/teleop_direct_execution_profile_20260921.json').read_text())['goal_step_limit'])
    cases=[]
    for row in events:
        if row['event']!='prefix_consistency_review':continue
        p=ActionPrefix(2)
        # Restore the actual logged predictions. No synthetic input clocks,
        # simulated joint motion, or assumption about timely delivery.
        p.actions=np.array(predictions[row['old_action_anchor']]['response']['raw_actions'])
        p.anchor=row['old_action_anchor'];p.index=row['cached_slot']
        fresh=np.array(predictions[row['fresh_action_anchor']]['response']['raw_actions'])
        comp=comparisons[row['frame']]
        old=p.review(fresh,row['fresh_action_anchor'],comp['previous_sent_goal'],limits)
        new=p.review(fresh,row['fresh_action_anchor'],comp['previous_sent_goal'],limits,
                     measured=comp['measured_before_command'])
        if old['reversal_joint_indices']!=row['reversal_joint_indices']:
            raise ValueError('Could not reproduce original decision at frame '+str(row['frame']))
        cases.append(dict(frame=row['frame'],old_reject=old['replace_prefix'],new_reject=new['replace_prefix'],
                          old_reversal=old['reversal_joint_indices'],new_reversal=new['reversal_joint_indices'],
                          remaining_reasons=new['reasons']))
    report=dict(scope='Recorded cache-review decisions only; other guards and timing are NOT replayed; no hardware or task-success evidence',
                run=str(args.run),robot_commands_sent=False,decisions=len(cases),
                original_rejected=sum(x['old_reject'] for x in cases),new_rejected=sum(x['new_reject'] for x in cases),
                removed_false_rejections=sum(x['old_reject'] and not x['new_reject'] for x in cases),
                newly_detected_rejections=sum(not x['old_reject'] and x['new_reject'] for x in cases),
                remaining_reasons=dict(Counter(r for x in cases for r in x['remaining_reasons'])),cases=cases)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':main()
