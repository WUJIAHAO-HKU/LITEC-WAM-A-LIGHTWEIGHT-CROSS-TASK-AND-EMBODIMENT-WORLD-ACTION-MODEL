"""Compare archived-RGB inference on exactly matched expert-state windows.

This is training-demonstration fitting, NOT a closed-loop success evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def index_windows(report):
    windows = {}
    for episode, item in report['episodes'].items():
        for row in item['windows']:
            key = (episode, row['frame'])
            if key in windows:
                raise ValueError(f'Duplicate window: {key}')
            windows[key] = row
    return windows


def metrics(rows):
    pred = np.asarray([r['prediction'] for r in rows], dtype=np.float64)
    target = np.asarray([r['target'] for r in rows], dtype=np.float64)
    if pred.shape != target.shape or pred.shape[1:] != (8, 12):
        raise ValueError('Expected aligned, nonempty [N,8,12] predictions')
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError('Nonfinite predictions or labels')
    error = np.abs(pred - target)
    tail = error[:, 1:]
    flat_index = np.unravel_index(tail.argmax(), tail.shape)
    return dict(windows=len(rows), first_mae=float(error[:, 0].mean()),
                chunk_mae=float(error.mean()), tail_mae=float(tail.mean()),
                tail_p95=float(np.quantile(tail, .95)),
                tail_p99=float(np.quantile(tail, .99)), tail_max=float(tail.max()),
                per_step_mae=error.mean(axis=(0, 2)).tolist(),
                per_joint_tail_mae=tail.mean(axis=(0, 1)).tolist(),
                gripper_mae=float(error[:, :, [5, 11]].mean()),
                worst_tail=dict(window_index=int(flat_index[0]),
                                action_step_one_based=int(flat_index[1]) + 2,
                                joint_index=int(flat_index[2])))


def compare(before, after):
    a, b = index_windows(before), index_windows(after)
    if not a or a.keys() != b.keys():
        raise ValueError('Reports must contain exactly the same nonempty set of windows')
    keys = sorted(a)
    for key in keys:
        for field in ('target', 'measured', 'time_from_start'):
            if not np.array_equal(a[key][field], b[key][field]):
                raise ValueError(f'Mismatched {field}: {key}')
    pairs = {}
    matched_pairs = []
    for episode in before['episodes']:
        aa, bb = (r['episodes'][episode]['pairs'] for r in (before, after))
        def pair_index(items):
            return {(r['source_frame'], r['fresh_frame'], r['slot']): r for r in items}
        ai, bi = pair_index(aa), pair_index(bb)
        if ai.keys() != bi.keys() or len(ai) != len(aa) or len(bi) != len(bb):
            raise ValueError(f'Mismatched or duplicate comparison pairs: {episode}')
        for key in ai:
            if ai[key]['expert_reference'] != bi[key]['expert_reference']:
                raise ValueError(f'Mismatched expert reference: {episode}, {key}')
            matched_pairs.append((ai[key], bi[key]))
    for slot in before['review_summary']:
        aa, bb = (r['review_summary'][slot] for r in (before, after))
        if aa['pairs'] != bb['pairs']:
            raise ValueError('Mismatched pair counts')
        valid = [(a, b) for a, b in matched_pairs
                 if a['slot'] == int(slot) and not a['expert_reference']['rejected']]
        pairs[str(int(slot)+1)] = dict(pairs=aa['pairs'],
            before_passed=aa['pairs']-aa['model_rejected'],
            after_passed=bb['pairs']-bb['model_rejected'],
            expert_rejected=aa['expert_rejected'],
            expert_admissible_pairs=len(valid),
            before_passed_expert_admissible=sum(not a['model']['rejected'] for a,b in valid),
            after_passed_expert_admissible=sum(not b['model']['rejected'] for a,b in valid))
    ma, mb = metrics([a[k] for k in keys]), metrics([b[k] for k in keys])
    improvements = {k: 100*(ma[k]-mb[k])/ma[k] if ma[k] else None
                    for k in ('first_mae','chunk_mae','tail_mae','tail_p95',
                              'tail_p99','tail_max','gripper_mae')}
    result = dict(scope='Full reviewed training demonstrations, actual archived RGB and expert states; NOT a model rollout.',
                  units='Recorded normalized joint command units, not degrees or Cartesian distance.',
                  robot_commands_sent=False, before_checkpoint=before['checkpoint'],
                  after_checkpoint=after['checkpoint'], before=ma, after=mb,
                  relative_error_reduction_percent=improvements,
                  consistency_by_action_step=pairs,
                  skipped_before=len(before['skipped']), skipped_after=len(after['skipped']),
                  episodes={})
    for episode in sorted(before['episodes']):
        ek = [k for k in keys if k[0] == episode]
        result['episodes'][episode] = dict(before=metrics([a[k] for k in ek]),
                                           after=metrics([b[k] for k in ek]))
    for name, scores in [('before', ma), ('after', mb)]:
        worst = scores['worst_tail']
        episode, frame = keys[worst['window_index']]
        worst.update(episode=episode, frame=frame)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
