"""Multi-episode tape-in adaptation. Offline only: no serial/camera/robot control."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from multitask_data import RealDataset
from multitask_wam import MultiTaskWAM
from so101_wam import build_backbone, denormalize
from train_multitask import load_policy
from train_so101_wam import atomic_save


def episode_pairs(data, ids):
    return [(i, t) for i in ids for t in range(data.c - 1, len(data.episodes[i]['state']) - data.h)]


@torch.no_grad()
def evaluate(model, data, ids):
    was_training = model.training
    model.eval()
    results = {}
    for i in ids:
        sums = {}
        count = 0
        pairs = episode_pairs(data, [i])
        for start in range(0, len(pairs), 32):
            v, s, task, a, f, q = data.batch(pairs[start:start + 32])
            pred, forecast = model.paired_prediction(v, s, task)
            # Also evaluate dynamics on measured commands (distinct from free policy forecast).
            observed = model.world(v, s, task, a)
            err = (denormalize(pred) - denormalize(a)).abs()
            values = {
                'action_mae': err.mean(),
                'first_action_mae': err[:, 0].mean(),
                'gripper_mae': err[..., [5, 11]].mean(),
                'endpoint_mse': (pred-a).square().mean(),
                'world_mse_given_real_actions': (observed['future']-f).square().mean(),
                'world_mse_given_predicted_actions': (forecast['future']-f).square().mean(),
                'persistence_world_mse': (v[:, -1, None]-f).square().mean(),
                'hold_position_action_mae': (denormalize(s[:, -1, None])-denormalize(a)).abs().mean(),
            }
            for key, val in values.items():
                sums[key] = sums.get(key, 0.) + val.item()*len(v)
            count += len(v)
        results[data.episodes[i]['recording']] = {**{k: v/count for k, v in sums.items()}, 'windows': count}
    results['macro'] = {k: float(np.mean([row[k] for row in results.values()])) for k in sums}
    model.train(was_training)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'base', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--holdout', help='Whole recording excluded from all training and checkpoint selection')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eval-every', type=int, default=1000)
    args = parser.parse_args()
    if args.holdout and args.resume:
        parser.error('Clean episode holdout must not warm start from real-data-adapted weights')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(.5)
    rng = np.random.default_rng(args.seed)
    data = RealDataset(args.cache)
    ids = list(range(len(data.episodes)))
    held = [i for i in ids if data.episodes[i]['recording'] == args.holdout]
    if args.holdout and len(held) != 1:
        raise ValueError('Holdout recording must exist exactly once')
    train = [i for i in ids if i not in held]
    original = torch.load(args.base, map_location='cpu', weights_only=False)
    model = load_policy(args.resume)[0] if args.resume else MultiTaskWAM(build_backbone(original), tasks=3).cuda()
    def core_unchanged():
        return all(torch.equal(value.cpu(), original['model'][key]) for key, value in model.backbone.state_dict().items())
    if not core_unchanged():
        raise RuntimeError('Unexpected frozen backbone')
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(counts=model.counts(), train_recordings=[data.episodes[i]['recording'] for i in train],
                  heldout_recordings=[data.episodes[i]['recording'] for i in held],
                  checkpoint_selection='training action/gripper error; holdout evaluated once after training',
                  task_id=1, scope='Offline imitation errors, NOT closed-loop success. Specialist; other task retention untested.')
    (args.output/'config.json').write_text(json.dumps(config, indent=2))
    print('CONFIG '+json.dumps(config), flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-5)
    best = float('inf')
    started = time.monotonic()
    model.train()
    for step in range(1, args.steps+1):
        pairs = [(int(i), int(rng.integers(data.c-1, len(data.episodes[i]['state'])-data.h)))
                 for i in rng.choice(train, args.batch)]
        batch = data.batch(pairs)
        for group in opt.param_groups:
            group['lr'] = args.lr*(.05+.95*.5*(1+math.cos(math.pi*(step-1)/max(1, args.steps-1))))
        opt.zero_grad(set_to_none=True)
        losses = model.objective(*batch, endpoint=True)
        if not torch.isfinite(losses['total']):
            raise RuntimeError('Nonfinite loss')
        losses['total'].backward()
        torch.nn.utils.clip_grad_norm_(params, 5.)
        opt.step()
        if step == 1 or step % 200 == 0:
            print('TRAIN '+json.dumps({'step':step, 'seconds':time.monotonic()-started,
                                     **{k:float(v.detach()) for k,v in losses.items()}}), flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            metrics = evaluate(model, data, train)
            score = metrics['macro']['action_mae'] + .5*metrics['macro']['gripper_mae']
            row = {'step':step, 'train_metrics':metrics, 'selection_score':score}
            with (args.output/'metrics.jsonl').open('a') as out:
                out.write(json.dumps(row)+'\n')
            print('FIT '+json.dumps(row), flush=True)
            if score < best:
                best = score
                atomic_save({'schema':'litec-wam.multitask-so101.v1', 'model':model.state_dict(),
                             'model_config':original['model_config'], 'rank':model.rank, 'tasks':model.tasks,
                             'step':step, 'seed':args.seed, 'config':config, 'train_metrics':metrics,
                             'task_manifest':data.payload['manifest'], 'physical_task_success':'NOT EVALUATED'},
                            args.output/'best.pt')
    if not core_unchanged():
        raise RuntimeError('Frozen core changed')
    model.load_state_dict(torch.load(args.output/'best.pt', map_location='cpu', weights_only=False)['model'])
    result = {'train':evaluate(model, data, train), 'holdout':evaluate(model, data, held) if held else None,
              'seconds':time.monotonic()-started, 'core_unchanged':True,
              'physical_task_success':'NOT EVALUATED', 'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9}
    (args.output/'completed.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
