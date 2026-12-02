"""Archived expert-state short-prefix assessment; NOT autonomous rollout."""
import argparse
import json
from pathlib import Path
import numpy as np


def assess(audit, spec):
    collected={}
    for episode,data in audit['episodes'].items():
        for name,(lo,hi) in spec['episodes'][episode].items():
            rows=[r for r in data['windows'] if lo<=r['frame']<hi]
            if not rows:continue
            collected.setdefault(name,[]).extend(rows)
    metrics={}
    for name,rows in collected.items():
        error=np.abs(np.asarray([r['prediction'] for r in rows])-np.asarray([r['target'] for r in rows]))
        metrics[name]={str(k):dict(windows=len(rows),mean=float(error[:,:k].mean()),
            p95=float(np.quantile(error[:,:k],.95)),maximum=float(error[:,:k].max())) for k in (1,2,4,8)}
    consistency={}
    for k in (2,4,8):
        total=0;admissible=0;passed=0;by_stage={}
        for episode,data in audit['episodes'].items():
            groups={}
            for row in data['pairs']:
                if row['slot']<k:groups.setdefault(row['source_frame'],{})[row['slot']]=row
            for frame,rows in groups.items():
                if set(rows)!=set(range(1,k)):continue
                total+=1
                ok=not any(r['expert_reference']['rejected'] for r in rows.values())
                agreed=ok and not any(r['model']['rejected'] for r in rows.values())
                admissible+=int(ok);passed+=int(agreed)
                for name,(lo,hi) in spec['episodes'][episode].items():
                    if lo<=frame<hi:
                        item=by_stage.setdefault(name,dict(complete_groups=0,expert_admissible=0,all_cached_steps_agreed=0))
                        item['complete_groups']+=1;item['expert_admissible']+=int(ok);item['all_cached_steps_agreed']+=int(agreed)
        consistency[str(k)]=dict(complete_groups=total,expert_admissible=admissible,
            all_cached_steps_agreed=passed,stages=by_stage)
    return dict(scope='Expert-state trajectories; cached/fresh comparisons are offline. No autonomous state propagation, live timing or success estimate.',
        robot_commands_sent=False,checkpoint=audit['checkpoint'],phase_prefix_errors=metrics,
        prefix_consistency=consistency,recommendation='Use fresh first action for initial human acceptance; later slots require existing fresh agreement. This report never authorizes motion.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phases',type=Path,default=Path(__file__).with_name('tape_critical_phases_20260922.json'))
    a=p.parse_args();r=assess(json.loads(a.audit.read_text()),json.loads(a.phases.read_text()))
    with a.output.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r['prefix_consistency']),flush=True)


if __name__=='__main__':main()
