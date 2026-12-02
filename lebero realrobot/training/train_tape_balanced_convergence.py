"""Offline fixed-architecture continuation; no robot I/O or deployment writes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools, get_batch
from repair_tape_transition_timing import evaluate, score
from center_timing_hold_bias import report_checks
from audit_tape_alignment_phases import command_phase
from cache_timestamped_shadow import tensor_digest
from train_distinct_future_feedback import native_scale


def phase_bucket(phase):
    # Mixed opening/closing has its own bucket: do not double-count samples.
    closing, opening = 'closing' in phase, 'opening' in phase
    if closing and opening:
        return 'mixed_gripper'
    if closing:
        return 'closing'
    if opening:
        return 'opening'
    return phase


def balanced_pairs(buckets, count, rng):
    keys = [k for k, v in buckets.items() if v]
    if not keys:
        raise ValueError('Empty training buckets')
    order = rng.permutation(len(keys))
    return [buckets[keys[order[i % len(keys)]]][rng.integers(len(buckets[keys[order[i % len(keys)]]]))]
            for i in range(count)]


def selection_objective(metrics, original, anchor):
    """Development ranking only; acceptance still requires every original guard."""
    violations = []
    for name, m in metrics.items():
        b = original[name]
        values = [max(0., m[k] - b[k]) for k in ('action_mae', 'first_mae', 'gripper_mae')]
        values.extend(max(0., x-y) for x, y in zip(m['first_joint_mae'], b['first_joint_mae']))
        values.append(max(0., m['gripper_mae'] - anchor[name]['gripper_mae']))
        for phase in ('holding', 'arm_moving'):
            if phase in m['phase']:
                values.append(max(0., m['phase'][phase]['first_mae'] - b['phase'][phase]['first_mae']))
        violations.append(sum(values))
    return score(metrics) + 2 * float(np.mean(violations))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'candidate', 'cache', 'spatial', 'data-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--min-steps', type=int, default=2000)
    p.add_argument('--max-steps', type=int, default=10000)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-6)
    a = p.parse_args()
    if not 0 < a.min_steps <= a.max_steps or min(a.batch, a.eval_every, a.patience) <= 0:
        p.error('Invalid step/batch/patience limits')
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(991)
    torch.cuda.set_per_process_memory_fraction(.35)
    rng = np.random.default_rng(991)
    parent = TimestampedTapeInference(a.parent, device='cuda').model.eval().requires_grad_(False)
    anchor = TimestampedTapeInference(a.candidate, device='cuda').model.eval().requires_grad_(False)
    model = TimestampedTapeInference(a.candidate, device='cuda').model.eval().requires_grad_(False)
    model.adapter[-1].requires_grad_(True)
    fixed = lambda m: tensor_digest({k:v for k,v in m.state_dict().items() if not k.startswith('adapter.2.')})
    invariant = fixed(model)
    if invariant != fixed(parent):
        raise ValueError('Unexpected changes outside existing final adapter layer')
    data = SpatialData(a.cache, a.spatial)
    temporal = TemporalData(data, a.data_root)
    pools = make_pools(data, temporal)
    profiles = ['recorded', 'train_6_10', 'train_8_6', 'train_drop']
    audits = ['nominal', 'recorded', 'dev_6p5_9', 'dev_9_7p5_drop']
    buckets = {}
    for name in profiles:
        buckets[name] = {}
        for pair in pools[name]['train']:
            bucket = phase_bucket(command_phase(temporal.rows[pair[0]], pair[1]))
            buckets[name].setdefault(bucket, []).append(pair)
    original = evaluate(parent, data, temporal, pools, audits)
    starting = evaluate(anchor, data, temporal, pools, audits)
    scope = dict(arguments={k:str(v) if isinstance(v, Path) else v for k,v in vars(a).items()},
                 trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),
                 component='Existing timing adapter final linear weight and bias; all other weights frozen',
                 bucket_counts={n:{k:len(v) for k,v in b.items()} for n,b in buckets.items()},
                 original_dev=original, starting_dev=starting,
                 scope='Reused within-demonstration development blocks, NOT unseen-episode or real-robot success',
                 labels_shifted=False, test_evaluated=False, robot_commands_sent=False, execution_authorized=False)
    (a.output/'scope.json').write_text(json.dumps(scope, indent=2))
    opt = torch.optim.AdamW(model.adapter[-1].parameters(), lr=a.lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=3, threshold=1e-5,
                                                         threshold_mode='abs', min_lr=6.25e-8)
    source = torch.load(a.candidate, map_location='cpu', weights_only=False)
    best_objective = selection_objective(starting, original, starting)
    best_step, eligible_step, eligible_score, stale = 0, None, float('inf'), 0
    best_eligible_objective = float('inf')
    losses = []

    def save(name, step, metrics):
        pack = {k:v for k,v in source.items() if k != 'optimizer'}
        pack.update(adapter={k:v.detach().cpu() for k,v in model.adapter.state_dict().items()},
                    step=step, continuation_source=str(a.candidate), execution_authorized=False,
                    fresh_validation_required=True, dev_metrics=metrics)
        torch.save(pack, a.output/name)

    save('best_research_NOT_DEPLOYABLE.pt', 0, starting)
    print('SETUP '+json.dumps(dict(trainable=scope['trainable_parameters'], objective=best_objective,
                                   buckets=scope['bucket_counts'])), flush=True)
    stop_reason = 'Maximum step budget reached; not a convergence claim'
    for step in range(1, a.max_steps+1):
        name = profiles[(step-1) % len(profiles)]
        pairs = balanced_pairs(buckets[name], a.batch, rng)
        v,s,t,actions,_,_,sp,dt = get_batch(data, temporal, pairs, name)
        hold = torch.tensor([command_phase(temporal.rows[i],j)=='holding' for i,j in pairs], device='cuda')
        with torch.no_grad():
            old = parent(v,s,t,sp,dt)[0]
            prior = anchor(v,s,t,sp,dt)[0]
        pred = model(v,s,t,sp,dt)[0]
        scale = native_scale(pred)
        err = (pred-actions).abs()*scale
        olderr = (old-actions).abs()*scale
        priorerr = (prior-actions).abs()*scale
        supervised = err.mean() + 2*err[:,0].mean() + err[...,[5,11]].mean()
        protect = torch.relu(err[:,0].mean(0)-olderr[:,0].mean(0)).mean()
        grip = torch.relu(err[...,[5,11]]-priorerr[...,[5,11]]).mean()
        wrist = (torch.relu(err[hold,:,9]-olderr[hold,:,9]).mean() if hold.any() else err.sum()*0)
        consistency = F.smooth_l1_loss((pred-prior)*scale, torch.zeros_like(pred), beta=.05)
        domain = (torch.relu(pred.abs()-1)*scale).square().amax((1,2)).mean()
        loss = supervised + 5*protect + 10*grip + 5*wrist + 2*consistency + domain
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.adapter[-1].parameters(), 1.)
        opt.step()
        losses.append(float(loss.detach()))
        if step % a.eval_every and step != a.max_steps:
            continue
        metrics = evaluate(model, data, temporal, pools, audits)
        flags = report_checks(metrics, original, starting)
        objective = selection_objective(metrics, original, starting)
        improved = objective < best_objective-1e-5
        if improved:
            best_objective, best_step = objective, step
            save('best_research_NOT_DEPLOYABLE.pt', step, metrics)
        eligible_progress = False
        if all(flags.values()) and score(metrics) < eligible_score:
            eligible_progress = score(metrics) < best_eligible_objective-1e-5
            eligible_score, eligible_step = score(metrics), step
            if eligible_progress:
                best_eligible_objective = eligible_score
            save('best_guarded_NOT_DEPLOYABLE.pt', step, metrics)
        stale = 0 if improved or eligible_progress else stale+1
        scheduler.step(objective)
        if fixed(model) != invariant:
            raise RuntimeError('Frozen weights changed')
        row = dict(step=step, examples_seen=step*a.batch, mean_train_loss=float(np.mean(losses)),
                   objective=objective, score=score(metrics), checks=flags, stale_evaluations=stale,
                   lr=opt.param_groups[0]['lr'], best_step=best_step, eligible_step=eligible_step, metrics=metrics)
        losses.clear()
        with (a.output/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='metrics'}), flush=True)
        save('last_NOT_DEPLOYABLE.pt', step, metrics)
        torch.save(dict(step=step, optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                        rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all(), stale=stale, best_objective=best_objective,
                        best_step=best_step, eligible_step=eligible_step, eligible_score=eligible_score),
                   a.output/'optimizer_state.pt')
        if step >= a.min_steps and stale >= a.patience:
            stop_reason = 'Development plateau: no sufficient ranking/guarded-score gain for patience window'
            break
    selected = 'best_guarded_NOT_DEPLOYABLE.pt' if eligible_step is not None else 'best_research_NOT_DEPLOYABLE.pt'
    chosen = torch.load(a.output/selected, map_location='cpu', weights_only=False)
    result = dict(completed_steps=step, selected_step=chosen['step'], selected_checkpoint=selected,
                  checks=report_checks(chosen['dev_metrics'], original, starting),
                  accepted_on_reused_development=eligible_step is not None, stop_reason=stop_reason,
                  base_unchanged=True, execution_authorized=False, robot_commands_sent=False,
                  test_evaluated=False, real_success_rate=None)
    (a.output/'final_audit.json').write_text(json.dumps(result, indent=2))
    print('COMPLETE '+json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
