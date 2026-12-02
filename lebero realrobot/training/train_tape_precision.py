"""Low-LR fixed-task fitting with resumable AdamW and action-led scheduling.

Offline training only. No camera/serial imports, scene auditing, or deployment.
"""
import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multitask_data import RealDataset
from so101_wam import denormalize
from train_multitask import load_policy
from train_so101_wam import atomic_save
from train_tape_episodes import episode_pairs
from train_tape_fixed_scene import audit, domain_penalty, fixed_training_loss
from tape_precision_state import ActionPlateau, capture_rng, restore_rng


def action_score(metrics):
    rows = list(metrics.values())
    return (sum(r['domain_rejected_chunks'] for r in rows),
        float(np.mean([r['first_mae']+.5*r['gripper_mae']+.5*r['moving_window_mae'] for r in rows])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('cache', 'resume', 'output'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--warm-start', action='store_true', help='Explicitly allow legacy weights without optimizer/RNG state')
    p.add_argument('--steps', type=int, default=60000, help='Total precision-stage steps; not an automatic convergence claim')
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-6)
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=500)
    p.add_argument('--min-steps', type=int, default=12000)
    p.add_argument('--patience', type=int, default=4)
    args = p.parse_args()
    if min(args.steps, args.batch, args.eval_every, args.save_every, args.patience) <= 0:
        p.error('Counts must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.35)
    model, parent = load_policy(args.resume)
    state = parent.get('precision_training_state')
    if state is None and not args.warm_start:
        raise ValueError('Legacy checkpoint lacks optimizer/RNG state; explicitly acknowledge --warm-start')
    if state is not None and args.warm_start:
        raise ValueError('Full checkpoint must restore optimizer; do not silently reset it')
    data = RealDataset(args.cache)
    ids = list(range(len(data.episodes)))
    recordings = [ep['recording'] for ep in data.episodes]
    if len(ids) != 3 or any(ep['task_id'] != 1 for ep in data.episodes):
        raise ValueError('Expected all three confirmed tape-in demonstrations')
    core_before = {k: v.detach().cpu().clone() for k, v in model.backbone.state_dict().items()}
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
    rng = np.random.default_rng(0)
    schedule = ActionPlateau(lr=args.lr, patience=args.patience, min_steps=args.min_steps)
    step, best_score, best_step = 0, None, 0
    latest_metrics = None
    inherited_best = None
    if state is not None:
        if state['batch'] != args.batch or state['recordings'] != recordings or state['eval_every'] != args.eval_every:
            raise ValueError('Exact resume requires matching batch, episode order, and evaluation interval')
        if state['cache'] != str(args.cache):
            raise ValueError('Exact resume requires the same data cache')
        if args.lr != state['initial_lr'] or args.patience != state['initial_patience'] or args.min_steps != state['min_steps']:
            raise ValueError('Resume schedule settings must match the saved run')
        inherited_best = args.resume.parent/'best.pt'
        if not inherited_best.exists():
            raise ValueError('Keep the run best.pt beside the full resume checkpoint')
        opt.load_state_dict(state['optimizer'])
        schedule = ActionPlateau(**state['scheduler'])
        step = int(state['step'])
        best_score = tuple(state['best_score'])
        best_step = state['best_step']
        latest_metrics = state['metrics']
        restore_rng(state['rng'], rng)
    if step >= args.steps:
        raise ValueError('Step ceiling must exceed restored step')
    args.output.mkdir(exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(resume_mode='full_optimizer_scheduler_rng' if state else 'legacy_weights_only_explicit',
        historical_moments_recoverable=bool(state), train_recordings=recordings,
        initial_checkpoint_step=parent['step'], shared_core_frozen=True,
        world_feedback=True, objective_unchanged_from_fixed_scene=True,
        heldout_scene_testing=False, physical_task_success='NOT EVALUATED', robot_commands_sent=False)
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    if inherited_best:
        # Preserve the best model even if a resume starts from a worse latest state.
        atomic_save(torch.load(inherited_best, map_location='cpu', weights_only=False), args.output/'best.pt')
    print('CONFIG '+json.dumps(config), flush=True)
    important = []
    for i in ids:
        ep = data.episodes[i]
        frames = []
        for _, frame in episode_pairs(data, [i]):
            delta = (denormalize(ep['action'][frame:frame+data.h])-denormalize(ep['state'][frame])).abs()
            if delta[:, [5, 11]].max() > 2 or delta[0].max() > 2:
                frames.append(frame)
        important.append(frames)
    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append('SIGTERM'))
    signal.signal(signal.SIGINT, lambda *_: stopping.append('SIGINT'))
    started = time.monotonic()

    def save(path):
        payload = {k: parent[k] for k in ('schema', 'model_config', 'rank', 'tasks', 'task_manifest')}
        payload.update(model=model.state_dict(), step=step, config=config,
            train_metrics=latest_metrics, physical_task_success='NOT EVALUATED',
            precision_training_state={'version': 1, 'step': step, 'optimizer': opt.state_dict(),
                'scheduler': schedule.state_dict(), 'rng': capture_rng(rng),
                'best_score': best_score, 'best_step': best_step, 'metrics': latest_metrics,
                'batch': args.batch, 'recordings': recordings, 'eval_every': args.eval_every,
                'cache': str(args.cache), 'initial_lr': args.lr,
                'initial_patience': args.patience, 'min_steps': args.min_steps})
        atomic_save(payload, path)

    def evaluate_training():
        nonlocal best_score, best_step, latest_metrics
        latest_metrics = audit(model, data, ids)
        score = action_score(latest_metrics)
        loss = fixed_training_loss(model, data, ids)
        if not math.isfinite(loss) or not all(math.isfinite(x) for x in score):
            raise RuntimeError('Nonfinite training diagnostics')
        lr_used = schedule.lr
        decision = schedule.update(step, score, loss)
        for group in opt.param_groups:
            group['lr'] = schedule.lr
        row = {'step': step, 'score': score, 'fixed_training_loss': loss,
            'lr_used': lr_used, 'next_lr': schedule.lr, 'scheduler': schedule.state_dict(),
            'metrics': latest_metrics, **decision}
        improved = best_score is None or score < best_score
        if improved:
            best_score, best_step = score, step
        with (args.output/'metrics.jsonl').open('a') as out:
            out.write(json.dumps(row)+'\n')
        if improved:
            save(args.output/'best.pt')
        save(args.output/'last.pt')
        print('FIT '+json.dumps(row), flush=True)
        return decision['plateau_stop']

    if state is None:
        evaluate_training()
    else:
        save(args.output/'last.pt')
    reason = 'step_ceiling_reached_not_a_convergence_claim'
    while step < args.steps:
        if stopping:
            reason = 'interrupted_with_full_state_saved'
            break
        model.train()
        pairs = []
        for i in rng.choice(ids, args.batch):
            frame = (int(rng.choice(important[i])) if important[i] and rng.random() < .5
                else int(rng.integers(data.c-1, len(data.episodes[i]['state'])-data.h)))
            pairs.append((int(i), frame))
        batch = data.batch(pairs)
        v, s, task, a, _, _ = batch
        opt.zero_grad(set_to_none=True)
        losses = model.objective(*batch, endpoint=True)
        pred = model.flow_prediction(model(v, s, task))
        first = F.mse_loss(pred[:, 0], a[:, 0])
        bounds = domain_penalty(pred)
        total = losses['total']+30*first+100*bounds
        if not torch.isfinite(total):
            raise RuntimeError('Nonfinite objective; previous checkpoint preserved')
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.)
        opt.step()
        step += 1
        if step == 1 or step % 250 == 0:
            print('TRAIN '+json.dumps({'step': step, 'lr': schedule.lr, 'total': total.item(),
                'loss_components_raw': {k: float(x.detach()) for k, x in losses.items()},
                'first': first.item(), 'domain': bounds.item(), 'seconds': time.monotonic()-started}), flush=True)
        if step % args.eval_every == 0:
            if evaluate_training():
                reason = 'action_and_training_loss_plateau_after_two_lr_reductions'
                break
        elif step % args.save_every == 0:
            save(args.output/'last.pt')
    if not all(torch.equal(v.cpu(), core_before[k]) for k, v in model.backbone.state_dict().items()):
        raise RuntimeError('Frozen core changed')
    save(args.output/'last.pt')
    result = {'step': step, 'best_step': best_step, 'best_score': best_score,
        'stop_reason': reason, 'seconds': time.monotonic()-started,
        'full_state_saved': True, 'core_unchanged': True,
        'physical_task_success': 'NOT EVALUATED', 'scene_audit_performed': False,
        'robot_commands_sent': False}
    (args.output/'completed.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
