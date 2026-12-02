"""Single-weight interpolation audit; TRAINING DEMO diagnostics, no robot I/O."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from multitask_data import RealDataset
from tape_temporal_data import TemporalData
from infer_tape_temporal import TimestampedTapeInference
from tape_e2e import forward_rgb, task_pairs
from audit_tape_e2e_stress import perturb
from validate_command_future_feedback import metrics
from train_so101_wam import atomic_save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('clean', 'robust', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    review = json.loads((root / 'tape_e2e_data_review.json').read_text())
    resolve = lambda x: (root / x).resolve()
    clean = torch.load(a.clean, weights_only=False, map_location='cpu')
    robust = torch.load(a.robust, weights_only=False, map_location='cpu')
    for pack in (clean, robust):
        if pack['schema'] != 'tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE' or pack['execution_authorized'] is not False:
            raise ValueError('Wrong checkpoint schema')
    if clean['parent'] != robust['parent']:
        raise ValueError('Different model ancestry')
    parent = TimestampedTapeInference(resolve(cfg['parent']), device='cuda').model.eval().requires_grad_(False)
    candidate = TimestampedTapeInference(resolve(cfg['parent']), device='cuda').model.eval().requires_grad_(False)
    data = RealDataset(resolve(cfg['cache']), device='cuda')
    temporal = TemporalData(data, resolve(cfg['data_root']))
    pairs = task_pairs(sorted(temporal.plans['recorded']), data.episodes, review, data.h)
    stress_pairs = [(i, t) for i, ep in enumerate(data.episodes) for t in review['episodes'][ep['recording']]['interaction_anchors'] if (i, t) in temporal.plans['recorded']]
    pixels = {}

    def batch(selected):
        images, states, times, tasks, targets = [], [], [], [], []
        for i, t in selected:
            ep = data.episodes[i]
            plan = temporal.plans['recorded'][(i, t)]
            views = []
            for vi, (role, ids) in enumerate(zip(('global', 'wrist'), plan['camera'])):
                frames = []
                for idx in ids:
                    key = (i, vi, idx)
                    if key not in pixels:
                        file = resolve(cfg['data_root']) / ep['recording'] / temporal.rows[i][idx]['images'][ep['mapping'][role]]
                        bgr = cv2.imread(str(file))
                        if bgr is None:
                            raise ValueError(str(file))
                        rgb = cv2.cvtColor(cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                        pixels[key] = torch.from_numpy(rgb).permute(2, 0, 1)
                    frames.append(pixels[key])
                views.append(torch.stack(frames))
            images.append(torch.stack(views, 1))
            states.append(ep['state'][plan['state']])
            times.append(plan['timing'])
            tasks.append(ep['task_id'])
            targets.append(ep['action'][t:t + data.h])
        return torch.stack(images).cuda(), torch.stack(states), torch.tensor(tasks, device='cuda'), torch.tensor(times, device='cuda', dtype=torch.float32), torch.stack(targets)

    @torch.no_grad()
    def audit(model):
        predictions, targets = [], []
        for start in range(0, len(pairs), 16):
            rgb, state, task, dt, target = batch(pairs[start:start + 16])
            predictions.append(forward_rgb(model, rgb, state, task, dt)[0])
            targets.append(target)
        pred, target = torch.cat(predictions), torch.cat(targets)
        m = metrics(pred, target)
        m['windows'] = len(pairs)
        episode = np.asarray([i for i, _ in pairs])
        m['episode'] = {data.episodes[i]['recording']: metrics(pred[episode == i], target[episode == i]) for i in sorted(set(episode))}
        rgb, state, task, dt, target = batch(stress_pairs)
        stress = {kind: metrics(forward_rgb(model, perturb(rgb, kind), state, task, dt)[0], target)
                  for kind in ('clean', 'dimmer', 'brighter', 'global_shift', 'wrist_shift', 'global_dim', 'wrist_dim')}
        score = float(np.mean([s['first_mae'] + s['chunk_mae'] + s['gripper_mae'] for k, s in stress.items() if k != 'clean']))
        return dict(clean=m, stress=stress, stress_score=score)

    report = dict(scope='TRAINING DEMO fitting and pixel perturbation diagnostics ONLY. These data were used to fit models; not independent validation or task success.',
                  clean_source=str(a.clean), robust_source=str(a.robust), source_steps=[clean['step'], robust['step']],
                  prescribed_alphas=[0., .25, .5, .75, 1.], candidates={}, selected_alpha=None,
                  robot_commands_sent=False, execution_authorized=False)
    baseline = audit(parent)
    report['parent'] = baseline
    best = baseline['stress_score']
    for alpha in report['prescribed_alphas']:
        weights = {k: (v if alpha == 0 else robust['model'][k] if alpha == 1 else
                       v if torch.equal(v, robust['model'][k]) else torch.lerp(v, robust['model'][k], alpha))
                   for k, v in clean['model'].items()}
        candidate.load_state_dict(weights, strict=True)
        r = audit(candidate)
        c, b = r['clean'], baseline['clean']
        checks = {key: c[key] <= 1.02 * b[key] + 1e-5 for key in ('first_mae', 'chunk_mae', 'gripper_mae', 'right_wrist_tail')}
        for ep in b['episode']:
            for key in ('first_mae', 'gripper_mae'):
                checks[ep + '/' + key] = c['episode'][ep][key] <= b['episode'][ep][key] * 1.05 + 1e-5
        checks['domain'] = c['violating_chunks'] <= b['violating_chunks'] and c['max_overshoot'] <= b['max_overshoot'] + .001
        checks['stress_10pct'] = r['stress_score'] < baseline['stress_score'] * .9
        r['checks'] = checks
        r['eligible_for_readonly_followup'] = all(checks.values())
        report['candidates'][str(alpha)] = r
        if all(checks.values()) and r['stress_score'] < best:
            best = r['stress_score']
            report['selected_alpha'] = alpha
            atomic_save(dict(schema='tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE', parent=clean['parent'], model=weights,
                             step=robust['step'], variant='joint_world_interpolated', source_steps=report['source_steps'],
                             source_checkpoints=[str(a.clean), str(a.robust)], alpha=alpha,
                             metrics=r, metric_role='TRAINING_FIT_ONLY_NOT_VALIDATION', execution_authorized=False),
                        a.output / 'selected_NOT_DEPLOYABLE.pt')
        print('ALPHA', alpha, json.dumps(dict(clean={k: c[k] for k in ('first_mae', 'chunk_mae', 'gripper_mae', 'right_wrist_tail', 'violating_chunks')}, stress_score=r['stress_score'], eligible=all(checks.values()))), flush=True)
        (a.output / 'audit.json').write_text(json.dumps(report, indent=2))
    print('SELECTED', report['selected_alpha'], flush=True)


if __name__ == '__main__':
    main()
