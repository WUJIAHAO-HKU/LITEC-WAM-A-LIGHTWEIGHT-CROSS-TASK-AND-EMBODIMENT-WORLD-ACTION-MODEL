"""Concentrated offline residual fitting. Never deploys or executes robot actions."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools, get_batch
from repair_tape_transition_timing import score
from center_timing_hold_bias import report_checks
from audit_tape_alignment_phases import command_phase
from train_tape_balanced_convergence import phase_bucket
from train_distinct_future_feedback import native_scale, measure
from tape_gripper_residual import GripperResidual, IsolatedGripperPolicy, causal_features, timing_gate, ARM_INDICES


@torch.no_grad()
def encode(parent, candidate, data, temporal, pairs, profile):
    fields = {k: [] for k in ('features', 'baseline', 'candidate', 'target', 'gate', 'episode')}
    phases = []
    for start in range(0, len(pairs), 64):
        selected = pairs[start:start+64]
        v, s, t, actions, _, _, sp, dt = get_batch(data, temporal, selected, profile)
        base, out = parent(v, s, t, sp, dt)
        cand = candidate(v, s, t, sp, dt)[0]
        values = dict(features=causal_features(out, s, dt), baseline=base, candidate=cand,
                      target=actions, gate=timing_gate(dt), episode=torch.tensor([i for i,j in selected], device=v.device))
        for k, val in values.items():
            fields[k].append(val.detach())
        phases.extend(command_phase(temporal.rows[i], j) for i,j in selected)
    return {**{k: torch.cat(v) for k,v in fields.items()}, 'phase_names': phases}


@torch.no_grad()
def summarize(pred, cache):
    result = measure(pred, cache)
    phases = cache['phase_names']
    result['phase'] = {}
    for phase in sorted(set(phases)):
        mask = torch.tensor([x == phase for x in phases], device=pred.device)
        result['phase'][phase] = measure(pred[mask], {'target': cache['target'][mask]})
    result['episode'] = {}
    for episode in cache['episode'].unique():
        mask = cache['episode'] == episode
        result['episode'][str(int(episode))] = measure(pred[mask], {'target': cache['target'][mask]})
    return result


def additional_checks(metrics, original):
    return dict(episode_nonregression=all(
        m['episode'][e][k] <= original[n]['episode'][e][k] + 1e-5
        for n,m in metrics.items() for e in m['episode'] for k in ('action_mae','first_mae','gripper_mae')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--min-steps', type=int, default=3000)
    p.add_argument('--eval-every', type=int, default=250)
    p.add_argument('--batch', type=int, default=128)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    scope = json.loads((root/'tape_balanced_convergence_20260921_v1/scope.json').read_text())
    resolve = lambda x: (root / x).resolve()
    paths = scope['arguments']
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(1021)
    torch.cuda.set_per_process_memory_fraction(.65)
    parent_path = resolve(paths['parent'])
    candidate_path = root/'tape_balanced_convergence_20260921_v1/best_research_NOT_DEPLOYABLE.pt'
    parent = TimestampedTapeInference(parent_path, device='cuda').model.eval().requires_grad_(False)
    candidate = TimestampedTapeInference(candidate_path, device='cuda').model.eval().requires_grad_(False)
    data = SpatialData(resolve(paths['cache']), resolve(paths['spatial']))
    temporal = TemporalData(data, resolve(paths['data_root']))
    pools = make_pools(data, temporal)
    profiles = ['recorded', 'train_6_10', 'train_8_6', 'train_drop']
    audits = ['nominal', 'recorded', 'dev_6p5_9', 'dev_9_7p5_drop']
    train, dev = {}, {}
    for names, split, destination in [(profiles, 'train', train), (audits, 'dev', dev)]:
        for name in names:
            destination[name] = encode(parent, candidate, data, temporal, pools[name][split], name)
            print('CACHE', split, name, len(pools[name][split]), flush=True)
    original = {n: summarize(c['baseline'], c) for n,c in dev.items()}
    anchor = {n: summarize(c['candidate'], c) for n,c in dev.items()}
    hybrid = {}
    for n,c in dev.items():
        prediction = c['baseline'].clone()
        prediction[..., [5,11]] = c['candidate'][..., [5,11]]
        hybrid[n] = summarize(prediction, c)
    (args.output/'controls.json').write_text(json.dumps(dict(original=original, coupled_candidate=anchor,
        isolated_candidate_grippers=hybrid, isolated_checks=report_checks(hybrid,original,anchor)), indent=2))
    # Normalization is fitted exclusively on the new branch's training partition.
    features = torch.cat([c['features'] for c in train.values()])
    mean, std = features.mean(0), features.std(0).clamp_min(.05)
    buckets = {}
    for n,c in train.items():
        keys = sorted({(int(e), phase_bucket(ph)) for e,ph in zip(c['episode'], c['phase_names'])})
        buckets[n] = [np.array([i for i,(e,ph) in enumerate(zip(c['episode'].tolist(), c['phase_names']))
                                if (e,phase_bucket(ph)) == k]) for k in keys]
    metadata = dict(parent=str(parent_path), candidate=str(candidate_path), execution_authorized=False,
        robot_commands_sent=False, test_evaluated=False, real_success_rate=None,
        scope='Reused within-demonstration development blocks; parent saw all four demos. NOT independent generalization.',
        architecture='Frozen parent + isolated gripper residual from causal context, predicted-world condition, observed states and timing',
        labels='Original recorded follower goals; no label shifts. Phase labels are training sampler annotations only.',
        unchanged='Both arms non-gripper commands are bitwise identical to parent; nominal zero-timing path unchanged',
        training_profiles=profiles, development_profiles=audits,
        added_parameters=(features.shape[-1]+1)*64+(64+1)*data.h*2)
    (args.output/'scope.json').write_text(json.dumps(metadata,indent=2))
    print('CONTROLS', json.dumps(dict(parent=score(original), candidate=score(anchor), hybrid=score(hybrid),
        hybrid_checks=report_checks(hybrid,original,anchor))), flush=True)
    results = []
    for run_index, protection in enumerate((1., 5., 20.)):
        torch.manual_seed(1021)  # matched initialization for the penalty comparison
        rng = np.random.default_rng(1021)
        model = GripperResidual(features.shape[-1], data.h).cuda()
        model.mean.copy_(mean); model.std.copy_(std)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=.5, min_lr=1e-7)
        best, best_eligible, best_step, stale = float('inf'), float('inf'), None, 0
        subdir = args.output/f'protection_{protection:g}'
        subdir.mkdir()
        print('TRAIN', protection, flush=True)
        for step in range(1, args.steps+1):
            name = profiles[(step-1)%len(profiles)]; c = train[name]; groups = buckets[name]
            order = rng.permutation(len(groups))
            indices = torch.tensor([rng.choice(groups[order[i%len(groups)]]) for i in range(args.batch)],device='cuda')
            base, target = c['baseline'][indices], c['target'][indices]
            prediction = model(base, c['features'][indices], c['gate'][indices])
            err = (prediction[..., [5,11]]-target[..., [5,11]]).abs()*50
            old = (base[..., [5,11]]-target[..., [5,11]]).abs()*50
            # Per-window protection cannot cancel a damaged joint against an improved joint.
            regression = torch.relu(err-old)
            delta = (prediction-base)[..., [5,11]]*50
            velocity = ((prediction[:,1:,[5,11]]-prediction[:,:-1,[5,11]])-
                        (target[:,1:,[5,11]]-target[:,:-1,[5,11]])).abs().mean()*50
            domain = (torch.relu(prediction.abs()-1)*native_scale(prediction)).square().mean()
            loss = err.mean()+2*err[:,0].mean()+protection*(regression.mean()+regression[:,0].mean())+.02*delta.square().mean()+.1*velocity+10*domain
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
            if step%args.eval_every and step != args.steps:
                continue
            metrics = {}
            with torch.no_grad():
                for n,cdev in dev.items():
                    pred = model(cdev['baseline'],cdev['features'],cdev['gate'])
                    if not torch.equal(pred[...,ARM_INDICES],cdev['baseline'][...,ARM_INDICES]):
                        raise RuntimeError('Non-gripper invariant failed')
                    if n=='nominal' and not torch.equal(pred,cdev['baseline']):
                        raise RuntimeError('Nominal parity failed')
                    metrics[n] = summarize(pred,cdev)
            flags = {**report_checks(metrics,original,anchor), **additional_checks(metrics,original)}
            current = score(metrics)
            violation = sum(max(0,m[k]-original[n][k]) for n,m in metrics.items() for k in ('action_mae','first_mae','gripper_mae'))
            objective = current+10*violation
            improved = objective < best-1e-5
            stale = 0 if improved else stale+1
            pack = dict(schema='isolated_gripper_residual_v1_NOT_DEPLOYABLE', **metadata,
                state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                feature_dimension=features.shape[-1], horizon=data.h, width=64, max_native=2., step=step,
                protection_weight=protection, metrics=metrics, checks=flags)
            if improved:
                best=objective
                torch.save(pack,subdir/'best_research_NOT_DEPLOYABLE.pt')
            if all(flags.values()) and current < best_eligible:
                best_eligible, best_step = current, step
                torch.save(pack,subdir/'best_guarded_NOT_DEPLOYABLE.pt')
            row=dict(step=step, loss=float(loss.detach()), score=current, objective=objective,
                     checks=flags, best_eligible_step=best_step, lr=opt.param_groups[0]['lr'], metrics=metrics)
            with (subdir/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k!='metrics'}),flush=True)
            scheduler.step(objective)
            torch.save(pack,subdir/'last_NOT_DEPLOYABLE.pt')
            torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),subdir/'optimizer.pt')
            if step>=args.min_steps and stale>=12:
                break
        # Verify the selected cached path against full causal model inference.
        selected=subdir/('best_guarded_NOT_DEPLOYABLE.pt' if best_step else 'best_research_NOT_DEPLOYABLE.pt')
        pack=torch.load(selected,map_location='cuda',weights_only=False)
        model.load_state_dict(pack['state_dict'])
        pairs=pools['recorded']['dev'][:16]
        v,s,t,_,_,_,sp,dt=get_batch(data,temporal,pairs,'recorded')
        with torch.no_grad():
            live=IsolatedGripperPolicy(parent,model)(v,s,t,sp,dt)[0]
            c=dev['recorded']; cached=model(c['baseline'][:16],c['features'][:16],c['gate'][:16])
            discrepancy=float(((live-cached)*native_scale(live)).abs().max())
        if discrepancy>.002:
            raise RuntimeError(f'Cached/live inference mismatch: {discrepancy}')
        result=dict(protection=protection,completed_steps=step,selected=str(selected),selected_step=pack['step'],
            accepted_on_reused_development=best_step is not None,checks=pack['checks'],score=score(pack['metrics']),
            cached_live_max_native_difference=discrepancy,real_success_rate=None,execution_authorized=False)
        (subdir/'final_audit.json').write_text(json.dumps(result,indent=2)); results.append(result)
    (args.output/'final_audit.json').write_text(json.dumps(dict(runs=results,**metadata),indent=2))
    print('COMPLETE',json.dumps(results),flush=True)


if __name__=='__main__':
    main()
