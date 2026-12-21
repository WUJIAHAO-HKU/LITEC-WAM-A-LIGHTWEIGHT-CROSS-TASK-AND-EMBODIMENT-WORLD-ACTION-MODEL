"""Read-only causal baselines: prior commands versus measured pose.

Past demonstration commands are available to the demonstrator controller, but
are NOT autonomous policy history. Results diagnose input sufficiency only.
"""
import json
from pathlib import Path
import numpy as np
import torch
from multitask_data import RealDataset
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools
from tape_e2e import task_pairs


def main():
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    review = json.loads((root / 'tape_e2e_data_review.json').read_text())
    data = RealDataset((root / cfg['cache']).resolve(), device='cpu')
    temporal = TemporalData(data, (root / cfg['data_root']).resolve())
    pools = make_pools(data, temporal)
    scale = torch.tensor([100] * 5 + [50] + [100] * 5 + [50])
    report = dict(scope='Causal input-sufficiency diagnostic, not autonomous success; previous demonstration commands are NOT the model own generated history.', profiles={})
    for profile in ('nominal', 'recorded'):
        pairs = task_pairs(pools[profile]['dev'], data.episodes, review, data.h)
        predictions = {n: [] for n in ('hold_measured', 'hold_previous_command', 'extrapolate_previous_commands')}
        labels = []
        for i, t in pairs:
            ep = data.episodes[i]
            state = ep['state'][t]
            prior, before = ep['action'][t - 1], ep['action'][t - 2]
            predictions['hold_measured'].append(state.expand(data.h, -1))
            predictions['hold_previous_command'].append(prior.expand(data.h, -1))
            # Only past timing and current observation clock; no future stamps.
            times = ep['time']
            dt = (times[t - 1] - times[t - 2]).clamp_min(.001)
            offsets = (times[t] - times[t - 1]) + torch.arange(data.h) * .094
            predictions['extrapolate_previous_commands'].append((prior[None] + offsets[:, None] / dt * (prior - before)[None]).clamp(-1, 1))
            labels.append(ep['action'][t:t + data.h])
        target = torch.stack(labels)
        results = {}
        for n, p in predictions.items():
            e = (torch.stack(p) - target).abs() * scale
            results[n] = dict(first_mae=float(e[:, 0].mean()), chunk_mae=float(e.mean()),
                              gripper_mae=float(e[..., [5, 11]].mean()), right_wrist_tail=float(e[:, 1:, 9].mean()))
        report['profiles'][profile] = dict(windows=len(pairs), variants=results)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
