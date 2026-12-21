"""Fit a zero-output feedback interface, using exact gradients through frozen flow.

All examples are reused demonstrations. Dev blocks select adapters only and
are NOT independent policy generalization, contact labels, or robot success.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools, get_batch
from cache_timestamped_shadow import tensor_digest
from validate_command_future_feedback import metrics
from learned_command_feedback import LearnedCommandFeedback, feedback_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--eval-every', type=int, default=250)
    parser.add_argument('--architecture', choices=('mlp', 'gated_future'), default='mlp')
    parser.add_argument('--rank', type=int, default=32)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve = lambda x: (root / x).resolve()
    torch.set_num_threads(2)
    torch.manual_seed(2193)
    torch.cuda.set_per_process_memory_fraction(.65)
    rng = np.random.default_rng(2193)
    parent = TimestampedTapeInference(resolve(cfg['parent']), device='cuda').model.eval().requires_grad_(False)
    original_digest = tensor_digest(parent.state_dict())
    data = SpatialData(resolve(cfg['cache']), resolve(cfg['spatial']))
    temporal = TemporalData(data, resolve(cfg['data_root']))
    pools = make_pools(data, temporal)

    @torch.no_grad()
    def encode(profile, split):
        pairs = pools[profile][split]
        fields = {}
        for start in range(0, len(pairs), 32):
            selected = pairs[start:start + 32]
            v, s, task, target, _, _, sp, dt = get_batch(data, temporal, selected, profile)
            base, out = parent(v, s, task, sp, dt)
            forecast = parent.base.world(v, s, task, base, out['context'])
            values = dict(features=feedback_features(out, forecast, s, dt),
                          condition=out['condition'], current=out['current'], base=base, target=target,
                          episode=torch.tensor([i for i, _ in selected], device='cuda'))
            for key, val in values.items():
                fields.setdefault(key, []).append(val)
        print('CACHE', profile, split, len(pairs), flush=True)
        return {k: torch.cat(v) for k, v in fields.items()}

    train = {n: encode(n, 'train') for n in ('nominal', 'recorded', 'train_6_10', 'train_8_6', 'train_drop')}
    dev = {n: encode(n, 'dev') for n in ('nominal', 'recorded', 'dev_6p5_9', 'dev_9_7p5_drop')}
    episode_names = [ep['recording'] for ep in data.episodes]
    del data, temporal
    torch.cuda.empty_cache()
    all_features = torch.cat([c['features'] for c in train.values()])
    hidden = train['nominal']['condition'].shape[-1]
    adapter = LearnedCommandFeedback(all_features.shape[-1], hidden, rank=args.rank, architecture=args.architecture).cuda()
    adapter.mean.copy_(all_features.mean(0))
    # Floors separately respect tiny predicted-latent deltas and context/state.
    floor = torch.full_like(adapter.std, .01)
    floor[:2 * hidden] = 1e-4
    adapter.std.copy_(torch.maximum(all_features.std(0), floor))
    del all_features
    scale = torch.tensor([100] * 5 + [50] + [100] * 5 + [50], device='cuda')
    tracked = ('chunk_mae', 'first_mae', 'gripper_mae', 'right_wrist_first', 'right_wrist_tail')

    def summarize(pred, c):
        result = metrics(pred, c['target'])
        result['episode'] = {episode_names[i]: metrics(pred[c['episode'] == i], c['target'][c['episode'] == i])
                             for i in c['episode'].unique().tolist()}
        result['left_gripper_mae'] = float(((pred[..., 5] - c['target'][..., 5]).abs() * 50).mean())
        result['right_gripper_mae'] = float(((pred[..., 11] - c['target'][..., 11]).abs() * 50).mean())
        return result

    baseline = {n: summarize(c['base'], c) for n, c in dev.items()}

    @torch.no_grad()
    def evaluate(mode='on'):
        results = {}
        checks = []
        for n, c in dev.items():
            features = c['features'].clone()
            if mode == 'shuffled_future':
                features[:, :2 * hidden] = features.flip(0)[:, :2 * hidden]
            elif mode == 'zero_future':
                features[:, :2 * hidden] = 0
            preds = []
            # Match cache batch shapes, avoiding GEMM-kernel rounding differences
            # being mistaken for a zero-initialization behavior change.
            for start in range(0, len(features), 32):
                sl = slice(start, start + 32)
                preds.append(adapter.action(parent, c['condition'][sl], c['current'][sl], features[sl], mode != 'off'))
            pred = torch.cat(preds)
            m = summarize(pred, c)
            b = baseline[n]
            failures = [k for k in (*tracked, 'left_gripper_mae', 'right_gripper_mae') if m[k] > b[k] + 1e-5]
            for ep, em in m['episode'].items():
                failures += [ep + '/' + k for k in tracked if em[k] > b['episode'][ep][k] + 1e-5]
            # No new out-of-domain entries, not merely an aggregate count.
            old_over = (c['base'].abs() - 1).clamp_min(0) * scale
            new_over = (pred.abs() - 1).clamp_min(0) * scale
            if (new_over > old_over + 1e-5).any():
                failures.append('domain_overshoot')
            m['nonregression_failures'] = failures
            m['max_change_native'] = float(((pred - c['base']).abs() * scale).max())
            checks.append(not failures)
            results[n] = m
        score = float(np.mean([m['chunk_mae'] + .5 * m['first_mae'] + .5 * m['gripper_mae'] + .25 * m['right_wrist_tail'] for m in results.values()]))
        return results, score, all(checks)

    initial, initial_score, initial_pass = evaluate()
    if max(v['max_change_native'] for v in initial.values()) > 1e-5 or not initial_pass:
        raise RuntimeError('Zero-initialized action parity failed: ' + json.dumps(initial))
    scope = dict(arguments=vars(args) | {'output': str(args.output)},
                 parent=str(resolve(cfg['parent'])), parent_digest=original_digest,
                 trainable_parameters=sum(p.numel() for p in adapter.parameters()),
                 train_windows={n: len(c['base']) for n, c in train.items()},
                 dev_windows={n: len(c['base']) for n, c in dev.items()}, baseline=baseline,
                 initialization_max_action_change_native=max(v['max_change_native'] for v in initial.values()),
                 scope='Purged adapter train/dev blocks on reused demonstrations; parent saw these demos. NOT independent policy generalization or success rate.',
                 feedback='Both-view predicted future difference, original condition, current state, past timing. No labels as features.',
                 frozen='All parent parameters, including dynamics experts and action flow. Gradient flows through frozen flow into new adapter.',
                 test_evaluated=False, execution_authorized=False, robot_commands_sent=False)
    (args.output / 'scope.json').write_text(json.dumps(scope, indent=2))
    print('START', json.dumps({k: scope[k] for k in ('trainable_parameters', 'train_windows', 'dev_windows')}), flush=True)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-5)
    names = list(train)
    best_score, best_step, last_improved = initial_score, 0, 0
    eligible_score, eligible_step = initial_score, None
    history = []
    started = time.monotonic()

    def save(name, step, result, score, optimizer=False):
        pack = dict(schema='learned_command_feedback_v1_NOT_DEPLOYABLE',
                    parent=scope['parent'], parent_digest=original_digest,
                    adapter={k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                    config=dict(input_dim=adapter.input_dim, hidden_dim=hidden, rank=adapter.rank,
                                bound=adapter.bound, architecture=adapter.architecture),
                    step=step, metrics=result, score=score, execution_authorized=False)
        if optimizer:
            pack.update(optimizer=opt.state_dict(), rng=rng.bit_generator.state, torch_rng=torch.get_rng_state())
        torch.save(pack, args.output / name)

    save('best_aggregate_NOT_DEPLOYABLE.pt', 0, initial, initial_score)
    for step in range(1, args.steps + 1):
        c = train[names[(step - 1) % len(names)]]
        indices = torch.as_tensor(rng.integers(len(c['base']), size=args.batch), device='cuda')
        pred = adapter.action(parent, c['condition'][indices], c['current'][indices], c['features'][indices])
        e = (pred - c['target'][indices]).abs() * scale
        old = (c['base'][indices] - c['target'][indices]).abs() * scale
        loss = e.mean() + .5 * e[:, 0].mean() + .5 * e[..., [5, 11]].mean() + .25 * e[:, 1:, 9].mean()
        # Penalize sacrificing an entire joint/horizon to improve the mean.
        loss += .5 * (e.mean(0) - old.mean(0)).clamp_min(0).mean()
        loss += 2 * ((pred.abs() - 1).clamp_min(0) * scale).mean()
        loss += .001 * adapter(c['features'][indices]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            result, score, passed = evaluate()
            if score < best_score - 1e-5:
                best_score, best_step, last_improved = score, step, step
                save('best_aggregate_NOT_DEPLOYABLE.pt', step, result, score)
            if passed and score < eligible_score - 1e-5:
                eligible_score, eligible_step = score, step
                save('eligible_NOT_DEPLOYABLE.pt', step, result, score)
            row = dict(step=step, train_batch_loss=float(loss), score=score, passed=passed,
                       recorded={k: result['recorded'][k] for k in tracked},
                       failure_count=sum(len(m['nonregression_failures']) for m in result.values()),
                       seconds=time.monotonic() - started, best_step=best_step, eligible_step=eligible_step)
            history.append(row)
            print('EVAL', json.dumps(row), flush=True)
            (args.output / 'progress.json').write_text(json.dumps(history, indent=2))
            save('last_NOT_DEPLOYABLE.pt', step, result, score, optimizer=True)
            if step >= 1500 and step - last_improved >= 1000:
                break
    last_metrics, last_score, last_passed = evaluate()
    best = torch.load(args.output / 'best_aggregate_NOT_DEPLOYABLE.pt', weights_only=False, map_location='cuda')
    adapter.load_state_dict(best['adapter'])
    ablations = {}
    for mode in ('on', 'off', 'zero_future', 'shuffled_future'):
        result, score, passed = evaluate(mode)
        ablations[mode] = dict(metrics=result, score=score, passed=passed)
    if tensor_digest(parent.state_dict()) != original_digest or any(p.grad is not None for p in parent.parameters()):
        raise RuntimeError('Frozen policy changed or acquired gradients')
    summary = dict(completed_steps=step, best_aggregate_step=best_step, eligible_step=eligible_step,
                   last_metrics=last_metrics, last_score=last_score,
                   baseline_score=initial_score, best_score=best_score, ablations=ablations,
                   parent_unchanged=True, robot_commands_sent=False, execution_authorized=False,
                   conclusion='Offline adapter selection only. No closed-loop success or deployment claim.')
    (args.output / 'result.json').write_text(json.dumps(summary, indent=2))
    print('DONE', json.dumps({k: summary[k] for k in ('completed_steps', 'best_aggregate_step', 'eligible_step', 'baseline_score', 'best_score')}), flush=True)


if __name__ == '__main__':
    main()
