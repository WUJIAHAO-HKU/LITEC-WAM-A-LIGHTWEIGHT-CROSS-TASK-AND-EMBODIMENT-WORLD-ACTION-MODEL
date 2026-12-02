"""Offline three-task refinement. No robot I/O; no claimed physical success.

Frozen visual targets; train dynamics/router, policy adapters, and RGB decoder.
Oracle features enter ONLY a labeled training/diagnostic branch. Deployment
forward remains MultiTaskWAM.forward without any future observations.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / 'local_runtime'))
import numpy as np
import torch
import torch.nn.functional as F
from multitask_data import RealDataset
from multitask_wam import ViewDecoder
from so101_wam import denormalize
from train_multitask import load_policy
from train_so101_wam import atomic_save
from spatial_residual_view_decoder import SpatialResidualViewDecoder


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def motion_weights(truth, current):
    # Training/evaluation weighting ONLY. Motion is not an annotated contact mask.
    magnitude = (truth - current).abs().mean(1, keepdim=True).detach()
    magnitude = F.avg_pool2d(magnitude, 5, 1, 2)
    return 1 + 4 * (magnitude / .20).clamp(0, 1)


def image_objective(prediction, truth, current):
    weights = motion_weights(truth, current)
    weighted = ((prediction - truth).abs() * weights).sum() / (weights.sum() * 3)
    edges = prediction.new_zeros(())
    for dim in (-1, -2):
        edges = edges + F.l1_loss(torch.diff(prediction, dim=dim), torch.diff(truth, dim=dim))
    return weighted + .25 * edges


def oracle_condition(model, out, visual, future):
    if hasattr(model,'condition_from_future'):
        return {**out,'condition':model.condition_from_future(out['context'],visual,future)}
    innovation = (future[:, :, 0] - visual[:, -1, 0, None]).mean(1)
    return {**out, 'condition': model.feedback_norm(out['context'] + model.world_feedback(innovation))}


def decode(decoder, features, current, visual, horizon):
    if isinstance(decoder, SpatialResidualViewDecoder):
        return decoder.dual(features, current, visual[:, -1], horizon)
    return decoder.dual(features)


def pixels(data, pairs, horizons, device):
    current = torch.stack([data.episodes[e]['pixels'][t] for e, t in pairs]).to(device).float() / 127.5 - 1
    truth = torch.stack([data.episodes[e]['pixels'][t + 1 + int(k)] for (e, t), k in zip(pairs, horizons)]).to(device).float() / 127.5 - 1
    return current, truth


@torch.no_grad()
def evaluate(model, decoder, data, split, stride=1):
    model.eval(); decoder.eval()
    result = {}
    for ep in data.episodes:
        task = ep['task_id']
        items = data.pairs(split, task)[::stride]
        stats = {k: [] for k in ('action_on', 'action_off', 'action_oracle', 'seed_action', 'seed_world', 'world', 'persistence_world', 'rgb', 'persistence_rgb', 'motion_rgb', 'motion_persistence_rgb', 'rgb_no_future', 'motion_rgb_no_future')}
        route_sum = torch.zeros(model.backbone.dynamics.router.out_features, device=data.device)
        route_count = 0
        for start in range(0, len(items), 8):
            pairs = items[start:start + 8]
            v, s, t, a, f, q = data.batch(pairs)
            out = model(v, s, t)
            stats['seed_action'].extend((denormalize(out['seed'])-denormalize(a)).abs().mean((1,2)).cpu().tolist())
            stats['seed_world'].extend((out['future']-f).square().mean((1,2,3)).cpu().tolist())
            pred = model.flow_prediction(out)
            off = model.flow_prediction(model(v, s, t, world_feedback=False))
            oracle = model.flow_prediction(oracle_condition(model, out, v, f))
            for key, value in [('action_on', pred), ('action_off', off), ('action_oracle', oracle)]:
                stats[key].extend((denormalize(value) - denormalize(a)).abs().mean((1, 2)).cpu().tolist())
            captured = {}
            hook = model.backbone.dynamics.register_forward_hook(lambda mod, inp, output: captured.update(logits=output[3]))
            forecast = model.world(v, s, t, a, out['context'])['future']
            hook.remove()
            logits = captured['logits']; vals, ids = logits.topk(model.backbone.dynamics.top_k, -1)
            weights = torch.zeros_like(logits).scatter(-1, ids, vals.softmax(-1))
            route_sum += weights.sum((0, 1)); route_count += weights.shape[0] * weights.shape[1]
            stats['world'].extend((forecast-f).square().mean((1, 2, 3)).cpu().tolist())
            stats['persistence_world'].extend((v[:, -1, None]-f).square().mean((1, 2, 3)).cpu().tolist())
            for k in (0, 3, 7):
                current, truth = pixels(data, pairs, [k]*len(pairs), data.device)
                rgb = decode(decoder, forecast[:, k], current, v, k+1)
                w = motion_weights(truth.flatten(0, 1), current.flatten(0, 1)).reshape(len(pairs), 2, 1, 128, 128)
                for key, value in [('rgb', rgb), ('persistence_rgb', current)]:
                    error = (value-truth).abs() * 127.5
                    stats[key].extend(error.mean((1, 2, 3, 4)).cpu().tolist())
                    motion_key = 'motion_rgb' if key == 'rgb' else 'motion_persistence_rgb'
                    stats[motion_key].extend(((error*w).sum((1, 2, 3, 4))/(w.sum((1, 2, 3, 4))*3)).cpu().tolist())
                no_future=decode(decoder,v[:,-1],current,v,k+1)
                error=(no_future-truth).abs()*127.5
                stats['rgb_no_future'].extend(error.mean((1,2,3,4)).cpu().tolist())
                stats['motion_rgb_no_future'].extend(((error*w).sum((1,2,3,4))/(w.sum((1,2,3,4))*3)).cpu().tolist())
        result[ep['task']] = {k: float(np.mean(val)) for k, val in stats.items()}
        result[ep['task']].update(windows=len(items), mean_expert_weights=(route_sum/route_count).cpu().tolist())
    keys = list(stats)
    result['macro'] = {k: float(np.mean([result[ep['task']][k] for ep in data.episodes])) for k in keys}
    result['scope'] = 'Purged within-recording blocks; offline errors, NOT closed-loop success or independent episodes.'
    result['split'] = split
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'checkpoint', 'decoder', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--batch', type=int, default=12)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=20260922)
    p.add_argument('--spatial-decoder', action='store_true')
    p.add_argument('--temporal-feedback', action='store_true')
    p.add_argument('--resume-auxiliary',action='store_true')
    p.add_argument('--seed-alignment',action='store_true')
    p.add_argument('--skip-test',action='store_true',help='Do not reuse previously inspected test blocks for candidate selection')
    p.add_argument('--innovation-renderer',action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3); torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model, parent = load_policy(args.checkpoint, args.device)
    if args.temporal_feedback:
        from temporal_feedback_wam import TemporalFeedbackWAM
        prior=model
        model=TemporalFeedbackWAM(prior.backbone,prior.rank,prior.tasks).to(args.device)
        missing=model.load_state_dict(prior.state_dict(),strict=False)
        assert not missing.unexpected_keys
        assert all(k.startswith('future_sequence_feedback.') for k in missing.missing_keys)
    decoder_data = torch.load(args.decoder, map_location='cpu', weights_only=False)
    decoder = ViewDecoder(decoder_data['hidden']).to(args.device)
    decoder.load_state_dict(decoder_data['model'], strict=True)
    if args.spatial_decoder:
        decoder = SpatialResidualViewDecoder(decoder_data['hidden'],innovation_only=args.innovation_renderer).to(args.device)
    if args.resume_auxiliary:
        decoder.load_state_dict(parent['auxiliary_decoder']['model'],strict=True)
    data = RealDataset(args.cache, args.device)
    # The cached target encoder remains frozen and bit-identical.
    model.backbone.dynamics.requires_grad_(True)
    dynamics_ids = {id(x) for x in model.backbone.dynamics.parameters()}
    adapters = [x for x in model.parameters() if x.requires_grad and id(x) not in dynamics_ids]
    opt = torch.optim.AdamW([{'params':adapters, 'lr':2e-5, 'initial_lr':2e-5},
                            {'params':model.backbone.dynamics.parameters(), 'lr':1e-5, 'initial_lr':1e-5},
                            {'params':decoder.parameters(), 'lr':1e-4, 'initial_lr':1e-4}], weight_decay=1e-5)
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(parent_checkpoint_sha256=sha(args.checkpoint), parent_decoder_sha256=sha(args.decoder),
                  cache_sha256=sha(args.cache), no_robot_io=True, task_success='NOT EVALUATED',
                  latest_20260922_recording_used_for_training=any(e['recording']=='trajectory_20260922_141658' for e in data.episodes),
                  selection='Minimize mean relative action/world/motion-RGB dev error; reject any task action MAE > baseline*1.05. Oracle gain is not a selection condition.',
                  routing='Small load-balance regularization; NO hand-assigned semantic expert labels.',
                  motion_weighting='Frame-difference loss weights, not ground-truth contact labels.',
                  decoder_variant=getattr(decoder,'variant','latent_only_v1'),
                  counts={'policy_total':sum(x.numel() for x in model.parameters()), 'policy_trainable':sum(x.numel() for x in model.parameters() if x.requires_grad), 'auxiliary_decoder':sum(x.numel() for x in decoder.parameters())})
    write_json(args.output/'config.json', config)
    print('BASELINE_START', flush=True)
    baseline = evaluate(model, decoder, data, 'dev')
    write_json(args.output/'baseline_dev.json', baseline)
    print('BASELINE '+json.dumps(baseline['macro']), flush=True)
    best_score = 1.; best_step = 0
    def save(name, step, metrics):
        payload = {**parent, 'model':model.state_dict(), 'step':step,
                   'model_variant':'temporal_feedback_v1' if args.temporal_feedback else 'multitask_v1',
                   'refinement_config':config, 'dev_metrics':metrics, 'physical_task_success':'NOT EVALUATED',
                   'task_manifest':data.payload['manifest'],
                   'auxiliary_decoder':{'model':decoder.state_dict(), 'hidden':decoder_data['hidden'], 'resolution':128,
                                        'variant':getattr(decoder,'variant','latent_only_v1')},
                   'shared_core_frozen':False, 'visual_encoder_frozen':True}
        atomic_save(payload, args.output/name)
    save('best.pt', 0, baseline)
    started = time.monotonic()
    with (args.output/'metrics.jsonl').open('w', encoding='utf-8', buffering=1) as log:
        for step in range(1, args.steps+1):
            model.train(); decoder.train()
            pairs = [(int(i), int(rng.choice(data.episodes[int(i)]['splits']['train']))) for i in rng.integers(len(data.episodes), size=args.batch)]
            v,s,t,a,f,q = data.batch(pairs)
            out = model(v,s,t)
            pred = model.flow_prediction(out)
            oracle = model.flow_prediction(oracle_condition(model, out, v, f))
            future = model.world(v,s,t,a,out['context'])
            horizons = rng.integers(0, data.h, size=args.batch)
            index = torch.arange(args.batch, device=args.device)
            current, truth = pixels(data, pairs, horizons, args.device)
            forecast_rgb = decode(decoder,future['future'][index, horizons],current,v,horizons+1)
            reconstructed = decode(decoder,f[index, horizons].detach(),current,v,horizons+1)
            losses = {'action':F.mse_loss(pred,a), 'gripper':F.mse_loss(pred[...,[5,11]],a[...,[5,11]]),
                      'oracle':F.mse_loss(oracle,a), 'world':F.mse_loss(future['future'],f.detach()),
                      'state':F.mse_loss(future['next_state'],q), 'balance':future['balance'],
                      'rgb':image_objective(forecast_rgb.flatten(0,1),truth.flatten(0,1),current.flatten(0,1)),
                      'reconstruction':image_objective(reconstructed.flatten(0,1),truth.flatten(0,1),current.flatten(0,1))}
            loss = 30*losses['action'] + 20*losses['gripper'] + 15*losses['oracle'] + 40*losses['world'] + 5*losses['state'] + losses['rgb'] + .5*losses['reconstruction'] + .01*losses['balance']
            if args.seed_alignment:
                losses['seed_action']=F.mse_loss(out['seed'],a)
                losses['seed_world']=F.mse_loss(out['future'],f.detach())
                seed_rgb=decode(decoder,out['future'][index,horizons],current,v,horizons+1)
                losses['seed_rgb']=image_objective(seed_rgb.flatten(0,1),truth.flatten(0,1),current.flatten(0,1))
                loss=loss+30*losses['seed_action']+40*losses['seed_world']+.5*losses['seed_rgb']
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(decoder.parameters()), 5.)
            for group in opt.param_groups:
                group['lr'] = group['initial_lr']*(.2+.8*.5*(1+math.cos(math.pi*step/args.steps)))
            opt.step()
            if step == 1 or step % 50 == 0:
                row = {'event':'train', 'step':step, 'seconds':time.monotonic()-started, **{k:float(x.detach()) for k,x in losses.items()}}
                log.write(json.dumps(row)+'\n'); print(json.dumps(row), flush=True)
            if step % args.eval_every == 0 or step == args.steps:
                metrics = evaluate(model,decoder,data,'dev')
                score = float(np.mean([metrics['macro'][k]/baseline['macro'][k] for k in ('action_on','world','motion_rgb')]))
                admissible = all(metrics[e['task']]['action_on'] <= baseline[e['task']]['action_on']*1.05 for e in data.episodes)
                improved = admissible and score < best_score
                if improved:
                    best_score=score; best_step=step; save('best.pt',step,metrics)
                row={'event':'dev','step':step,'score':score,'admissible':admissible,'selected':improved,'metrics':metrics}
                log.write(json.dumps(row)+'\n'); print(json.dumps(row),flush=True)
        save('last.pt',args.steps,metrics)
    # Test is evaluated ONCE after selection. It is never used to choose a checkpoint.
    selected = torch.load(args.output/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(selected['model']); decoder.load_state_dict(selected['auxiliary_decoder']['model'])
    if not args.skip_test:
        test = evaluate(model,decoder,data,'test',stride=1)
        write_json(args.output/'selected_test.json',test)
    write_json(args.output/'completed.json',{'best_step':best_step,'dev_score':best_score,'seconds':time.monotonic()-started,
                'checkpoint_sha256':sha(args.output/'best.pt'),'new_physical_trials':0,'task_success':'NOT EVALUATED'})
    print('COMPLETE '+str(args.output),flush=True)


if __name__ == '__main__':
    main()
