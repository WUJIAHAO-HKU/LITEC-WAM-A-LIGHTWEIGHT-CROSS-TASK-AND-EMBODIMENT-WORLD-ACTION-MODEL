import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
run = root / 'tape_balanced_convergence_20260921_v1'
scope = json.loads((run / 'scope.json').read_text())
rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
chosen = next(x['metrics'] for x in rows if x['step'] == 600)
for profile, old in scope['original_dev'].items():
    new = chosen[profile]
    print(profile, json.dumps({k: [old[k], new[k]] for k in ('action_mae', 'first_mae', 'gripper_mae')}))
    print('phase first MAE', {k: [v['first_mae'], new['phase'][k]['first_mae']] for k, v in old['phase'].items()})
    print('joint delta', np.round(np.array(new['first_joint_mae']) - old['first_joint_mae'], 6).tolist())
run = root / 'tape_convergence_20260920_v1'
rows = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
for row in [rows[-min(101,len(rows))], rows[-1]]:
    print('LONG', row['step'], json.dumps(row['metrics']), json.dumps(row.get('convergence')))
