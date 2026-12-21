import json
from pathlib import Path

root = Path(__file__).resolve().parent
c = json.loads((root/'tape_isolated_gripper_20260921_v1/controls.json').read_text())
for n, m in c['isolated_candidate_grippers'].items():
    b = c['original'][n]
    print(n, 'gripper MAE', b['gripper_mae'], '->', m['gripper_mae'])
    for e, v in m['episode'].items():
        print('episode',e,{k:round(v[k]-b['episode'][e][k],7) for k in ('action_mae','first_mae','gripper_mae')})
    for ph,v in m['phase'].items():
        print('phase',ph,'grip',round(v['gripper_mae']-b['phase'][ph]['gripper_mae'],7))
