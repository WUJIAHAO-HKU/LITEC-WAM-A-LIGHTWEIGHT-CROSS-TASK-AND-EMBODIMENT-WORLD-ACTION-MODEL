"""Read-only fit audit: distinguish training improvement from dev degradation."""
import argparse
import json
from pathlib import Path
import torch
from infer_tape_temporal import TimestampedTapeInference
from train_tape_spatial import SpatialData
from tape_temporal_data import TemporalData
from train_spatial_future_feedback import make_pools, get_batch
from learned_command_feedback import LearnedCommandFeedback, feedback_features
from validate_command_future_feedback import metrics
from cache_timestamped_shadow import tensor_digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    cfg = json.loads((root / 'tape_balanced_convergence_20260921_v1/scope.json').read_text())['arguments']
    resolve = lambda p: (root / p).resolve()
    torch.set_num_threads(2)
    parent = TimestampedTapeInference(resolve(cfg['parent']), device='cuda').model.eval().requires_grad_(False)
    adapters = {}
    for name in ('best_aggregate', 'last'):
        saved = torch.load(args.directory / (name + '_NOT_DEPLOYABLE.pt'), weights_only=False, map_location='cuda')
        if tensor_digest(parent.state_dict()) != saved['parent_digest']:
            raise ValueError('Wrong frozen parent')
        model = LearnedCommandFeedback(**saved['config']).cuda().eval()
        model.load_state_dict(saved['adapter'])
        adapters[name] = model
    data = SpatialData(resolve(cfg['cache']), resolve(cfg['spatial']))
    temporal = TemporalData(data, resolve(cfg['data_root']))
    pools = make_pools(data, temporal)
    report = dict(robot_commands_sent=False, execution_authorized=False, profiles={})
    with torch.inference_mode():
        for profile in ('nominal', 'recorded', 'train_6_10', 'train_8_6', 'train_drop'):
            pairs = pools[profile]['train']
            collected = {n: [] for n in ('baseline', *adapters)}
            targets = []
            for start in range(0, len(pairs), 32):
                v, s, task, target, _, _, sp, dt = get_batch(data, temporal, pairs[start:start + 32], profile)
                base, out = parent(v, s, task, sp, dt)
                world = parent.base.world(v, s, task, base, out['context'])
                features = feedback_features(out, world, s, dt)
                collected['baseline'].append(base.cpu())
                for name, model in adapters.items():
                    collected[name].append(model.action(parent, out['condition'], out['current'], features).cpu())
                targets.append(target.cpu())
            target = torch.cat(targets)
            report['profiles'][profile] = {n: metrics(torch.cat(vals), target) for n, vals in collected.items()}
            print(profile, json.dumps({n: {k: m[k] for k in ('chunk_mae', 'first_mae', 'right_wrist_tail')} for n, m in report['profiles'][profile].items()}), flush=True)
    path = args.directory / 'training_fit_audit.json'
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
