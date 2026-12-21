"""Paired raw-RGB fine-tuning with/without auxiliary world supervision.

Both variants have identical initial weights, original world-feedback forward,
training pairs, input augmentation and action loss. The control still contains
the world pathway; it is NOT advertised as a world-free architecture.
"""
import argparse
import copy
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools, get_batch
from audit_tape_alignment_phases import command_phase
from validate_command_future_feedback import metrics
from tape_e2e import trainable_groups, encode_rgb, forward_rgb, task_pairs, phase_sample, augment_views
from train_so101_wam import atomic_save
from audit_tape_e2e_stress import perturb as fixed_perturb


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--accumulate', type=int, default=2)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--min-steps', type=int, default=1000)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--curriculum', choices=('mixed', 'clean_first', 'robust_vision'), default='mixed')
    p.add_argument('--initialize-directory', type=Path)
    p.add_argument('--visual-lr-scale', type=float, default=.2)
    p.add_argument('--fit-scope', choices=('purged_train', 'full_demonstrations'), default='purged_train',
                   help='Full demonstrations intentionally consume previous holdout frames: fit diagnostics ONLY, never validation claims.')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    review = json.loads((root / 'tape_e2e_data_review.json').read_text())
    resolve = lambda s: (root / s).resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(2194)
    torch.cuda.set_per_process_memory_fraction(.8)
    rng = np.random.default_rng(2194)
    parent_path = resolve(cfg['parent'])
    parent = TimestampedTapeInference(parent_path, device='cuda').model.eval().requires_grad_(False)
    data = SpatialData(resolve(cfg['cache']), resolve(cfg['spatial']))
    temporal = TemporalData(data, resolve(cfg['data_root']))
    original_pools = make_pools(data, temporal)
    pools = {n: {k: task_pairs(v, data.episodes, review, data.h) for k, v in d.items()} for n, d in original_pools.items()}
    full_fit = a.fit_scope == 'full_demonstrations'
    if full_fit:
        for name in pools:
            candidates = ([(i, t) for i, ep in enumerate(data.episodes) for t in range(data.c - 1, len(ep['state']) - data.h)]
                          if name == 'nominal' else sorted(temporal.plans[name]))
            pools[name]['train'] = task_pairs(candidates, data.episodes, review, data.h)
    profiles = (('recorded', 'recorded', 'recorded', 'nominal') if a.curriculum in ('clean_first', 'robust_vision')
                else ('recorded', 'nominal', 'recorded', 'train_6_10', 'train_8_6', 'train_drop'))
    audits = ('nominal', 'recorded', 'dev_6p5_9', 'dev_9_7p5_drop')
    rgb_episodes = []
    for ep, rows in zip(data.episodes, temporal.rows):
        if ep['mapping'] != review['physical_views']:
            raise ValueError('Unexpected physical-view mapping: ' + ep['recording'])
        all_views = []
        folder = resolve(cfg['data_root']) / ep['recording']
        for role in ('global', 'wrist'):
            images = []
            for row in rows:
                path = folder / row['images'][ep['mapping'][role]]
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError('Missing real RGB ' + str(path))
                images.append(cv2.cvtColor(cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            all_views.append(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2))
        rgb_episodes.append(torch.stack(all_views, 1).to('cuda'))
        print('RGB_LOADED', ep['recording'], len(rows), ep['mapping'], flush=True)

    def batch(pairs, profile):
        values = get_batch(data, temporal, pairs, profile)
        images = []
        for i, t in pairs:
            ids = [list(range(t - data.c + 1, t + 1))] * 2 if profile == 'nominal' else temporal.plans[profile][(i, t)]['camera']
            images.append(torch.stack([rgb_episodes[i][idx, view] for view, idx in enumerate(ids)], 1))
        return torch.stack(images), values

    def region(i, t):
        return any(abs(t - anchor) <= 12 for anchor in review['episodes'][data.episodes[i]['recording']]['interaction_anchors'])

    buckets = {}
    for profile in set(profiles):
        buckets[profile] = {}
        for pair in pools[profile]['train']:
            i, t = pair
            b = buckets[profile].setdefault(i, dict(all=[], interaction=[], transition=[]))
            b['all'].append(pair)
            if region(i, t):
                b['interaction'].append(pair)
            if 'closing' in command_phase(temporal.rows[i], t) or 'opening' in command_phase(temporal.rows[i], t):
                b['transition'].append(pair)
    scale = torch.tensor([100] * 5 + [50] + [100] * 5 + [50], device='cuda')

    @torch.no_grad()
    def evaluate(model, use_original=False, feedback=True, full_train=False):
        model.eval()
        result = {}
        for name in audits:
            pairs = (original_pools if use_original else pools)[name]['train' if full_train else 'dev']
            predictions, targets, ep_ids, near, phase, measured, world_errors = [], [], [], [], [], [], []
            for start in range(0, len(pairs), a.batch):
                ids = pairs[start:start + a.batch]
                rgb, (v, s, task, target, future, q, sp, dt) = batch(ids, name)
                pred, out, visual = forward_rgb(model, rgb, s, task, dt, feedback=feedback)
                observed = model.base.world(visual, s, task, target, out['context'])
                predictions.append(pred)
                targets.append(target)
                measured.append(((observed['next_state'] - q).abs() * scale).mean((1, 2)))
                world_errors.append((observed['future'] - future).square().mean((1, 2, 3)))
                ep_ids.extend(i for i, _ in ids)
                near.extend(region(i, t) for i, t in ids)
                phase.extend(command_phase(temporal.rows[i], t) for i, t in ids)
            pred, target = torch.cat(predictions), torch.cat(targets)
            m = metrics(pred, target)
            m['metric_role'] = ('TRAINING_FIT_ONLY_NOT_VALIDATION' if full_fit or full_train else 'within_demo_development_not_independent_policy_generalization')
            m['windows'] = len(pairs)
            m['joint_error_p95'] = float(torch.quantile(((pred - target).abs() * scale).flatten(), .95))
            m['world_latent_mse'] = float(torch.cat(world_errors).mean())
            m['world_state_mae'] = float(torch.cat(measured).mean())
            m['episode'] = {data.episodes[i]['recording']: metrics(pred[np.asarray(ep_ids) == i], target[np.asarray(ep_ids) == i]) for i in sorted(set(ep_ids))}
            m['interaction'] = metrics(pred[near], target[near]) if any(near) else None
            m['interaction_windows'] = sum(near)
            m['phase'] = {ph: dict(windows=phase.count(ph), **metrics(pred[np.asarray(phase) == ph], target[np.asarray(phase) == ph])) for ph in sorted(set(phase))}
            result[name] = m
        return result

    def score(result):
        return float(np.mean([m['first_mae'] + m['chunk_mae'] + m['gripper_mae'] + .5 * m['right_wrist_tail']
                              + (m['interaction']['first_mae'] + m['interaction']['gripper_mae'] if m['interaction'] else 0)
                              for m in result.values()]))

    stress_pairs = [(i, t) for i, ep in enumerate(data.episodes)
                    for t in review['episodes'][ep['recording']]['interaction_anchors']
                    if (i, t) in temporal.plans['recorded']]

    @torch.no_grad()
    def stress_metrics(model):
        model.eval()
        rgb, (v, s, task, target, future, q, sp, dt) = batch(stress_pairs, 'recorded')
        result = {}
        for kind in ('clean', 'dimmer', 'brighter', 'global_shift', 'wrist_shift', 'global_dim', 'wrist_dim'):
            predicted = forward_rgb(model, fixed_perturb(rgb, kind), s, task, dt)[0]
            result[kind] = metrics(predicted, target)
        return result

    def selection_value(result, stress=None):
        if stress is None:
            return score(result)
        # Explicit TRAINING diagnostic objective: clean trajectory fit plus
        # prespecified saved-frame nuisance sensitivity. Not a success metric.
        stress_score = float(np.mean([m['first_mae'] + m['chunk_mae'] + m['gripper_mae'] for k, m in stress.items() if k != 'clean']))
        return score(result) + stress_score

    # Audit raw RGB reconstruction against the pre-existing cached-feature path.
    with torch.no_grad():
        parity = []
        for profile in ('nominal', 'recorded'):
            rgb, (v, s, task, target, future, q, sp, dt) = batch(pools[profile]['dev'][:a.batch], profile)
            old = parent(v, s, task, sp, dt)[0]
            raw = forward_rgb(parent, rgb, s, task, dt)[0]
            parity.append(float(((raw - old).abs() * scale).max()))
        if max(parity) > .1:
            raise RuntimeError('Raw/cached visual pipeline mismatch: ' + str(parity))
    baseline = evaluate(parent)
    baseline_original = evaluate(parent, use_original=True)
    baseline_full_fit = evaluate(parent, full_train=True) if full_fit else None
    baseline_stress = stress_metrics(parent) if a.curriculum == 'robust_vision' else None
    names = ('action_only', 'joint_world')
    models = {n: copy.deepcopy(parent) for n in names}
    warm_start_steps = {}
    if a.initialize_directory:
        for n, model in models.items():
            initial = torch.load(a.initialize_directory / (n + '_best_NOT_DEPLOYABLE.pt'), map_location='cuda', weights_only=False)
            if initial.get('schema') != 'tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE' or initial['variant'] != n or initial['execution_authorized'] is not False:
                raise ValueError('Incorrect warm-start checkpoint')
            model.load_state_dict(initial['model'], strict=True)
            warm_start_steps[n] = initial['step']
    for model in models.values():
        model.base.backbone.temporal.flatten_parameters()
    groups = {n: trainable_groups(m, a.lr, a.visual_lr_scale) for n, m in models.items()}
    opts = {n: torch.optim.AdamW(groups[n], weight_decay=1e-5) for n in names}
    schedulers = {n: torch.optim.lr_scheduler.ReduceLROnPlateau(opts[n], factor=.5, patience=2, threshold=1e-4, min_lr=1e-8) for n in names}
    counts = {g['name']: sum(p.numel() for p in g['params']) for g in groups[names[0]]}
    starting_metrics = {n: evaluate(models[n]) for n in names} if a.initialize_directory else {n: baseline for n in names}
    current_stress = {n: stress_metrics(models[n]) if a.curriculum == 'robust_vision' else None for n in names}
    scope = dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                 parent=str(parent_path), review=review, trainable_by_component=counts,
                 total_trainable=sum(counts.values()), raw_vs_cache_max_native=parity,
                 warm_start_steps=warm_start_steps, starting_metrics=starting_metrics,
                 baseline_stress=baseline_stress, starting_stress=copy.deepcopy(current_stress),
                 stress_pairs=stress_pairs, selection_objective='Clean composite + mean(first+chunk+gripper) over six fixed visual perturbations' if a.curriculum == 'robust_vision' else 'Clean composite',
                 partitions={n: {s: len(v) for s, v in d.items()} for n, d in pools.items()},
                 training_buckets={p: {str(i): {k: len(v) for k, v in b.items()} for i, b in bs.items()} for p, bs in buckets.items()},
                 baseline=baseline, baseline_original_windows=baseline_original, baseline_full_fit=baseline_full_fit,
                 comparison='Same architecture/start/inputs/sampling/action losses. action_only omits auxiliary latent and next-state world losses; both retain the learned world-feedback path.',
                 target_encoder='Fixed pre-existing cached visual encoder. Future labels are never policy inputs.',
                 scope=('FULL DEMONSTRATION FITTING: previous train/dev/test frames inside valid task intervals all enter fitting. Reported errors are TRAINING DIAGNOSTICS ONLY, not validation, generalization or success.' if full_fit
                        else 'Single-task four-demo fitting. Purged within-demo dev, NOT independent generalization or physical success.'),
                 former_holdout_frames_used_for_training=full_fit,
                 acceptance='At least 10% composite dev improvement, <=2% aggregate first/gripper/right-wrist regression per profile, <=5% per-episode first/gripper regression, and no added domain excursions.',
                 action_labels_shifted=False, test_evaluated=False, independent_test_available=not full_fit,
                 robot_commands_sent=False, execution_authorized=False)
    (a.output / 'scope.json').write_text(json.dumps(scope, indent=2))
    best = {n: selection_value(starting_metrics[n], current_stress[n]) for n in names}
    best_steps = {n: 0 for n in names}
    stale = {n: 0 for n in names}
    print('SETUP', json.dumps(dict(counts=counts, baseline_score=score(baseline), dev_windows={n: m['windows'] for n, m in baseline.items()}, parity=parity)), flush=True)

    def save(n, filename, step, result, resume=False):
        payload = dict(schema='tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE', parent=str(parent_path),
                       model={k: v.detach().cpu() for k, v in models[n].state_dict().items()},
                       variant=n, step=step, metrics=result, warm_start_steps=warm_start_steps,
                       fit_scope=a.fit_scope, curriculum=a.curriculum,
                       vision_stress=current_stress[n],
                       execution_authorized=False)
        if resume:
            payload.update(optimizer=opts[n].state_dict(), scheduler=schedulers[n].state_dict(),
                           rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                           best_score=best[n], best_step=best_steps[n], stale=stale[n])
        atomic_save(payload, a.output / (n + '_' + filename + '_NOT_DEPLOYABLE.pt'))

    for n in names:
        save(n, 'best', 0, starting_metrics[n])
    started = time.monotonic()
    sums = {n: [] for n in names}
    grad_audit = {}
    for step in range(1, a.steps + 1):
        for n in names:
            models[n].train()
            opts[n].zero_grad(set_to_none=True)
        for micro in range(a.accumulate):
            profile = profiles[(step * a.accumulate + micro - a.accumulate) % len(profiles)]
            pairs = phase_sample(buckets[profile], a.batch, rng)
            rgb, (v, s, task, actions, future, q, sp, dt) = batch(pairs, profile)
            # Mild view-specific brightness perturbation shared by both variants;
            # 75% clean samples preserve precise imitation of original views.
            if a.curriculum == 'mixed' and rng.random() < .25:
                factors = torch.tensor(rng.uniform(.95, 1.05, (a.batch, 1, 2, 1, 1, 1)), device='cuda', dtype=torch.float32)
                rgb = (rgb.float() * factors).clamp(0, 255)
            augmented_rgb = augment_views(rgb, rng) if a.curriculum == 'robust_vision' else None
            for n in names:
                model = models[n]
                pred, out, visual = forward_rgb(model, rgb, s, task, dt)
                error = (pred - actions) * scale
                huber = F.smooth_l1_loss(error, torch.zeros_like(error), reduction='none', beta=.2)
                loss = huber.mean() + 2 * huber[:, 0].mean() + huber[..., [5, 11]].mean() + .5 * huber[:, 1:, 9].mean()
                derivative = ((pred[:, 1:] - pred[:, :-1]) - (actions[:, 1:] - actions[:, :-1])) * scale
                loss += .25 * F.smooth_l1_loss(derivative, torch.zeros_like(derivative), beta=.2)
                loss += 5 * (((pred.abs() - 1).clamp_min(0) * scale).square().amax((1, 2))).mean()
                # Preserve coordinates of the pretrained latent space, without
                # freezing the encoder or imposing action-level imitation of parent.
                loss += .05 * F.mse_loss(visual, v.detach())
                if augmented_rgb is not None:
                    augmented_pred, _, augmented_visual = forward_rgb(model, augmented_rgb, s, task, dt)
                    augmented_error = (augmented_pred - actions) * scale
                    ah = F.smooth_l1_loss(augmented_error, torch.zeros_like(augmented_error), reduction='none', beta=.2)
                    loss += ah.mean() + 2 * ah[:, 0].mean() + ah[..., [5, 11]].mean() + .5 * ah[:, 1:, 9].mean()
                    loss += 5 * (((augmented_pred.abs() - 1).clamp_min(0) * scale).square().amax((1, 2))).mean()
                    # Clean reference is current model, detached ONLY on this
                    # consistency term; clean action supervision still updates it.
                    change = (augmented_pred - pred.detach()) * scale
                    loss += .5 * F.smooth_l1_loss(change, torch.zeros_like(change), beta=.2)
                    loss += .1 * F.mse_loss(augmented_visual, visual.detach())
                if n == 'joint_world':
                    observed = model.base.world(visual, s, task, actions, out['context'])
                    state_error = (observed['next_state'] - q) * scale
                    loss += 10 * F.mse_loss(observed['future'], future.detach())
                    loss += .15 * F.smooth_l1_loss(state_error, torch.zeros_like(state_error), beta=.2)
                    loss += .001 * observed['balance']
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite training loss')
                (loss / a.accumulate).backward()
                sums[n].append(float(loss.detach()))
        for n in names:
            if step == 1:
                grad_audit[n] = {g['name']: dict(parameters=sum(p.numel() for p in g['params']),
                                                 receiving_gradient=sum(p.numel() for p in g['params'] if p.grad is not None),
                                                 grad_abs_sum=sum(float(p.grad.abs().sum()) for p in g['params'] if p.grad is not None)) for g in groups[n]}
                if any(g['grad_abs_sum'] == 0 for g in grad_audit[n].values()):
                    raise RuntimeError('Expected component has no gradient: ' + json.dumps(grad_audit[n]))
            torch.nn.utils.clip_grad_norm_([p for p in models[n].parameters() if p.requires_grad], 5.)
            opts[n].step()
        if step == 1:
            (a.output / 'gradient_audit.json').write_text(json.dumps(grad_audit, indent=2))
            print('GRADIENTS_VERIFIED', json.dumps(grad_audit), flush=True)
        if step % a.eval_every and step != a.steps:
            continue
        for n in names:
            result = evaluate(models[n])
            current_stress[n] = stress_metrics(models[n]) if a.curriculum == 'robust_vision' else None
            value = selection_value(result, current_stress[n])
            if value < best[n] - 1e-4:
                best[n], best_steps[n], stale[n] = value, step, 0
                save(n, 'best', step, result)
            else:
                stale[n] += 1
            schedulers[n].step(value)
            save(n, 'last', step, result, resume=True)
            row = dict(step=step, variant=n, score=value, best_step=best_steps[n],
                       mean_train_loss=float(np.mean(sums[n])), metrics=result,
                       vision_stress=current_stress[n],
                       lr=[g['lr'] for g in opts[n].param_groups], seconds=time.monotonic() - started)
            sums[n].clear()
            with (a.output / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            print('EVAL', json.dumps({k: v for k, v in row.items() if k not in ('metrics', 'vision_stress')} | {'recorded': {k: result['recorded'][k] for k in ('first_mae', 'chunk_mae', 'gripper_mae', 'right_wrist_tail', 'violating_chunks')}, 'stress_first': {k: v['first_mae'] for k, v in current_stress[n].items()} if current_stress[n] else None}), flush=True)
        if step >= a.min_steps and min(stale.values()) >= a.patience:
            break
    final = dict(completed_steps=step, variants={}, robot_commands_sent=False, execution_authorized=False, test_evaluated=False,
                 metric_role='TRAINING_FIT_ONLY_NOT_VALIDATION' if full_fit else 'within_demo_dev',
                 former_holdout_frames_used_for_training=full_fit)
    for n in names:
        checkpoint = torch.load(a.output / (n + '_best_NOT_DEPLOYABLE.pt'), weights_only=False, map_location='cuda')
        models[n].load_state_dict(checkpoint['model'])
        m = evaluate(models[n])
        checks = dict(composite_10pct=score(m) <= .9 * score(baseline))
        for prof in audits:
            b, c = baseline[prof], m[prof]
            checks[prof + '/domain'] = c['violating_chunks'] <= b['violating_chunks'] and c['max_overshoot'] <= b['max_overshoot'] + .001
            for key in ('first_mae', 'gripper_mae', 'right_wrist_tail'):
                checks[prof + '/' + key] = c[key] <= b[key] * 1.02 + 1e-5
            for ep in b['episode']:
                for key in ('first_mae', 'gripper_mae'):
                    checks[prof + '/' + ep + '/' + key] = c['episode'][ep][key] <= b['episode'][ep][key] * 1.05 + 1e-5
        final['variants'][n] = dict(best_step=best_steps[n], checks=checks, offline_candidate_passed=all(checks.values()) and not full_fit,
                                   fit_diagnostic_checks_passed=all(checks.values()) if full_fit else None,
                                   metrics=m, world_feedback_off=evaluate(models[n], feedback=False),
                                   original_untrimmed_dev=evaluate(models[n], use_original=True),
                                   full_training_fit=evaluate(models[n], full_train=True) if full_fit else None)
        if a.curriculum == 'robust_vision':
            final['variants'][n]['vision_stress'] = stress_metrics(models[n])
    (a.output / 'result.json').write_text(json.dumps(final, indent=2))
    print('COMPLETE', json.dumps(dict(steps=step, best_steps=best_steps, passed={n: v['offline_candidate_passed'] for n, v in final['variants'].items()})), flush=True)


if __name__ == '__main__':
    main()
