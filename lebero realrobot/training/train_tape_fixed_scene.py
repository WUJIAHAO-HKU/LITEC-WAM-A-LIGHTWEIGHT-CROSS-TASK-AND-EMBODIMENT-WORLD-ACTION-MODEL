"""Fixed-scene three-demo fitting, with intact world feedback and no robot I/O.

All demonstrations are training data. Metrics are fitting diagnostics, never
held-out generalization or task success. Original checkpoints are preserved.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multitask_data import RealDataset
from so101_wam import denormalize
from train_multitask import load_policy
from train_so101_wam import atomic_save
from train_tape_episodes import episode_pairs, evaluate


def domain_penalty(actions):
    # Every joint, including grippers, is in [-1,1] after normalization.
    # This trains raw outputs; it does not clip away errors or relax limits.
    return torch.relu(actions.abs()-1).square().mean()


@torch.no_grad()
def fixed_training_loss(model, data, ids):
    """Repeatable training-subset objective, not an independent validation set."""
    model.eval()
    chosen = []
    for i in ids:
        pairs = episode_pairs(data, [i])
        chosen.extend(pairs[k] for k in np.linspace(0, len(pairs)-1, min(128, len(pairs)), dtype=int))
    values = []
    # Flow loss samples noise; fix it and restore training RNG afterward.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20260919)
        for start in range(0, len(chosen), 32):
            batch = data.batch(chosen[start:start+32])
            v, s, t, a, _, _ = batch
            loss = model.objective(*batch, endpoint=True)['total']
            pred = model.flow_prediction(model(v, s, t))
            loss = loss + 30*F.mse_loss(pred[:, 0], a[:, 0]) + 100*domain_penalty(pred)
            values.append((loss.item(), len(v)))
    return sum(loss*n for loss, n in values)/sum(n for _, n in values)


@torch.no_grad()
def audit(model, data, ids):
    model.eval()
    output = {}
    for i in ids:
        pairs = episode_pairs(data, [i])
        first_errors, grip_errors, overshoots, moving_errors = [], [], [], []
        for start in range(0, len(pairs), 64):
            v, s, t, a, _, _ = data.batch(pairs[start:start+64])
            pred = model.flow_prediction(model(v, s, t))
            err = (denormalize(pred)-denormalize(a)).abs()
            # Per-joint normalization scales, not angular degrees.
            scale = pred.new_tensor([100]*5+[50]+[100]*5+[50])
            overshoots.append((torch.relu(pred.abs()-1)*scale).amax((1, 2)).cpu())
            first_errors.append(err[:, 0].flatten().cpu())
            grip_errors.append(err[..., [5, 11]].flatten().cpu())
            active = (denormalize(a)-denormalize(s[:, -1, None])).abs().amax((1, 2)) > 3
            if active.any():
                moving_errors.append(err[active].flatten().cpu())
        first = torch.cat(first_errors)
        overshoot = torch.cat(overshoots)
        output[data.episodes[i]['recording']] = {
            'first_mae': first.mean().item(), 'first_p95': torch.quantile(first, .95).item(),
            'gripper_mae': torch.cat(grip_errors).mean().item(),
            'moving_window_mae': torch.cat(moving_errors).mean().item() if moving_errors else None,
            'domain_rejected_chunks': int((overshoot > 2).sum()),
            'max_domain_overshoot_native': overshoot.max().item(), 'windows': len(pairs)}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'resume', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--steps', type=int, default=24000)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--eval-every', type=int, default=2000)
    p.add_argument('--saved-scene', type=Path,
                   help='Optional saved camera history for a post-training diagnostic, never live control')
    p.add_argument('--until-plateau', action='store_true')
    p.add_argument('--min-steps', type=int, default=24000)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--relative-improvement', type=float, default=.005)
    args = p.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.35)
    data = RealDataset(args.cache)
    model, parent = load_policy(args.resume)
    ids = list(range(len(data.episodes)))
    if len(ids) != 3 or any(ep['task_id'] != 1 for ep in data.episodes):
        raise ValueError('Expected exactly three tape-in demonstrations')
    core_before = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(scope='Single fixed-scene task fitting on all three demonstrations',
        train_recordings=[ep['recording'] for ep in data.episodes],
        world_feedback=True, shared_core_frozen=True, synthetic_data=False,
        visual_augmentation=False, important_window_fraction=.5,
        additional_first_step_weight=30, additional_domain_weight=100,
        real_world_success='NOT EVALUATED', robot_commands_sent=False)
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    important = []
    for i in ids:
        frames = []
        ep = data.episodes[i]
        for _, frame in episode_pairs(data, [i]):
            delta = (denormalize(ep['action'][frame:frame+data.h])-denormalize(ep['state'][frame])).abs()
            if delta[:, [5, 11]].max() > 2 or delta[0].max() > 2:
                frames.append(frame)
        important.append(frames)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
    rng = np.random.default_rng(0)
    best = None
    watch_best = None
    stale = 0
    reductions = 0
    current_lr = args.lr
    stop_reason = 'step_budget_reached_not_a_convergence_claim'
    started = time.monotonic()
    for step in range(args.steps+1):
        if step:
            model.train()
            pairs = []
            for i in rng.choice(ids, args.batch):
                frame = (int(rng.choice(important[i])) if important[i] and rng.random() < .5
                    else int(rng.integers(data.c-1, len(data.episodes[i]['state'])-data.h)))
                pairs.append((int(i), frame))
            batch = data.batch(pairs)
            v, s, t, a, _, _ = batch
            for group in opt.param_groups:
                group['lr'] = (current_lr if args.until_plateau else
                    args.lr*(.05+.95*.5*(1+math.cos(math.pi*(step-1)/max(1, args.steps-1)))))
            opt.zero_grad(set_to_none=True)
            losses = model.objective(*batch, endpoint=True)
            pred = model.flow_prediction(model(v, s, t))
            first = F.mse_loss(pred[:, 0], a[:, 0])
            bounds = domain_penalty(pred)
            total = losses['total'] + 30*first + 100*bounds
            if not torch.isfinite(total):
                raise RuntimeError('Nonfinite objective')
            total.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.)
            opt.step()
            if step == 1 or step % 500 == 0:
                print('TRAIN '+json.dumps({'step': step, 'loss': total.item(),
                    'first_loss': first.item(), 'domain_loss': bounds.item(),
                    'seconds': time.monotonic()-started}), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = audit(model, data, ids)
            rows = list(metrics.values())
            score = (sum(r['domain_rejected_chunks'] for r in rows),
                float(np.mean([r['first_mae']+.5*r['gripper_mae']+.5*r['moving_window_mae'] for r in rows])))
            record = {'step': step, 'score': score, 'metrics': metrics}
            plateau_stop = False
            if args.until_plateau:
                stable_loss = fixed_training_loss(model, data, ids)
                watched = np.array([stable_loss, score[1],
                    float(np.mean([r['gripper_mae'] for r in rows]))])
                improved = watch_best is None or np.any(watched < watch_best*(1-args.relative_improvement))
                if improved:
                    stale = 0
                    watch_best = watched.copy() if watch_best is None else np.minimum(watch_best, watched)
                else:
                    stale += 1
                record.update(fixed_training_loss=stable_loss, plateau_stale_evaluations=stale,
                    learning_rate=current_lr, learning_rate_reductions=reductions)
                if stale >= args.patience:
                    if reductions < 2:
                        current_lr *= .5
                        reductions += 1
                        stale = 0
                    elif step >= args.min_steps:
                        plateau_stop = True
                        stop_reason = 'training_loss_and_action_metrics_plateau_after_two_lr_reductions'
            with (args.output/'metrics.jsonl').open('a') as out:
                out.write(json.dumps(record)+'\n')
            print('FIT '+json.dumps(record), flush=True)
            if best is None or score < best:
                best = score
                saved = {k: parent[k] for k in ('schema', 'model_config', 'rank', 'tasks', 'task_manifest')}
                saved.update(model=model.state_dict(), step=step, seed=0, config=config,
                    train_metrics=metrics, physical_task_success='NOT EVALUATED')
                atomic_save(saved, args.output/'best.pt')
            if plateau_stop:
                print('PLATEAU_STOP '+json.dumps(record), flush=True)
                break
    if not all(torch.equal(v.cpu(), core_before[k]) for k, v in model.backbone.state_dict().items()):
        raise RuntimeError('Frozen core changed')
    saved = torch.load(args.output/'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    result = {'selected_step': saved['step'], 'train': evaluate(model, data, ids),
        'audit': audit(model, data, ids), 'seconds': time.monotonic()-started,
        'finished_step': step, 'stop_reason': stop_reason,
        'convergence_scope': 'Training-subset plateau only; does not establish physical success or global optimality',
        'core_unchanged': True, 'physical_task_success': 'NOT EVALUATED', 'robot_commands_sent': False}
    (args.output/'completed.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE '+json.dumps(result), flush=True)
    if args.saved_scene:
        subprocess.run([sys.executable, str(Path(__file__).with_name('audit_tape_saved_scene.py')),
            '--scene', str(args.saved_scene), '--checkpoint', str(args.resume),
            '--checkpoint', str(args.output/'best.pt'), '--output', str(args.output/'saved_scene_audit.json'),
            '--device', 'cpu'], check=True)


if __name__ == '__main__':
    main()
