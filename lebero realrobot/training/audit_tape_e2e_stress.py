"""Fixed physical-view perturbations on saved demonstrations; no live control.

These are augmented TRAINING DEMO diagnostics, not independent robot trials.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from infer_tape_e2e import load_candidate
from infer_tape_temporal import TimestampedTapeInference
from multitask_data import RealDataset
from tape_temporal_data import TemporalData
from tape_e2e import forward_rgb
from validate_command_future_feedback import metrics


def perturb(rgb, kind):
    if kind == 'clean':
        return rgb
    x = rgb.clone().float()
    if kind == 'dimmer':
        return (x * .8).clamp(0, 255)
    if kind == 'brighter':
        return (x * 1.2).clamp(0, 255)
    view = 0 if kind.startswith('global') else 1
    if kind.endswith('shift'):
        # Replicate padding, NOT periodic wrap-around that fabricates objects.
        original = x[:, :, view].clone()
        x[:, :, view, :, :, 2:] = original[..., :-2]
        x[:, :, view, :, :, :2] = original[..., :1]
    elif kind.endswith('dim'):
        x[:, :, view] *= .8
    else:
        raise ValueError(kind)
    return x.clamp(0, 255)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    review = json.loads((root / 'tape_e2e_data_review.json').read_text())
    resolve = lambda s: (root / s).resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = RealDataset(resolve(cfg['cache']), device='cuda')
    temporal = TemporalData(data, resolve(cfg['data_root']))
    candidate, saved = load_candidate(a.checkpoint, 'cuda')
    baseline = TimestampedTapeInference(resolve(cfg['parent']), device='cuda').model.eval().requires_grad_(False)
    # Selected visually before any model fitting, with no label-based selection.
    pairs = [(i, t) for i, e in enumerate(data.episodes) for t in review['episodes'][e['recording']]['interaction_anchors'] if (i, t) in temporal.plans['recorded']]
    images, states, timings, tasks, targets = [], [], [], [], []
    for i, t in pairs:
        ep = data.episodes[i]
        plan = temporal.plans['recorded'][(i, t)]
        views = []
        for role, ids in zip(('global', 'wrist'), plan['camera']):
            pictures = []
            for idx in ids:
                path = resolve(cfg['data_root']) / ep['recording'] / temporal.rows[i][idx]['images'][ep['mapping'][role]]
                bgr = cv2.imread(str(path))
                if bgr is None:
                    raise ValueError('Unreadable saved image ' + str(path))
                pictures.append(cv2.cvtColor(cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            views.append(torch.from_numpy(np.stack(pictures)).permute(0, 3, 1, 2))
        images.append(torch.stack(views, 1))
        states.append(ep['state'][plan['state']])
        timings.append(plan['timing'])
        tasks.append(ep['task_id'])
        targets.append(ep['action'][t:t + data.h])
    rgb = torch.stack(images).cuda()
    state = torch.stack(states)
    timing = torch.tensor(timings, device='cuda', dtype=torch.float32)
    task = torch.tensor(tasks, device='cuda')
    target = torch.stack(targets)
    scale = state.new_tensor([100] * 5 + [50] + [100] * 5 + [50])
    report = dict(checkpoint=str(a.checkpoint), step=saved['step'], variant=saved['variant'],
                  scope='Augmented TRAINING DEMO observations. Label-preserving pixel perturbations, NOT new scenes or physical task success.',
                  pairs=pairs, robot_commands_sent=False, execution_authorized=False, results={})
    with torch.inference_mode():
        for name, model in (('parent', baseline), ('candidate', candidate)):
            clean = forward_rgb(model, rgb, state, task, timing)[0]
            result = {}
            for kind in ('clean', 'dimmer', 'brighter', 'global_shift', 'wrist_shift', 'global_dim', 'wrist_dim'):
                pred = forward_rgb(model, perturb(rgb, kind), state, task, timing)[0]
                m = metrics(pred, target)
                shift = (pred - clean).abs() * scale
                m['max_action_change_from_clean'] = float(shift.max())
                m['mean_action_change_from_clean'] = float(shift.mean())
                result[kind] = m
            report['results'][name] = result
    a.output.write_text(json.dumps(report, indent=2))
    for kind in report['results']['parent']:
        print(kind, json.dumps({n: {k: report['results'][n][kind][k] for k in ('first_mae', 'chunk_mae', 'gripper_mae', 'violating_chunks', 'max_action_change_from_clean')} for n in ('parent', 'candidate')}), flush=True)


if __name__ == '__main__':
    main()
