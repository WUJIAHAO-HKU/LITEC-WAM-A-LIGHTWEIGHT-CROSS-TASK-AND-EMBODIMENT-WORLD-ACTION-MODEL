"""Saved-input counterfactuals. Diagnostic only; no actuator commands or labels invented."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from infer_tape_wam import TapeInPolicy, LOW, HIGH
from multitask_data import RealDataset
from so101_wam import normalize, denormalize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'cache', 'scene', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    model = TapeInPolicy(args.checkpoint).model
    data = RealDataset(args.cache)
    row = json.loads((args.scene/'input_samples.jsonl').read_text().splitlines()[0])
    states = torch.tensor([r['native_state'] for r in row['observations']], device='cuda')
    live_q = normalize(states)[None]
    features = []
    with torch.no_grad():
        for role in ('global', 'wrist'):
            images = []
            for index in row['frames']:
                raw = cv2.imread(str(args.scene/role/f'{index:06d}.png'))
                if raw is None:
                    raise ValueError('Missing saved image')
                images.append(cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB), (64, 64), interpolation=cv2.INTER_AREA))
            x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float()/127.5-1
            features.append(model.backbone.visual(x))
        live_v = torch.stack(features, 1)[None]
        cases = [('live', live_v, live_q, None)]
        nearest = []
        for ep in data.episodes:
            name = ep['recording'].split('_')[-1]
            v = ep['visual'][:5][None]
            q = ep['state'][:5][None]
            target = ep['action'][4:12][None]
            cases.extend([(name+'_demo', v, q, target),
                (name+'_demo_images_live_state', v, live_q, None),
                (name+'_live_images_demo_state', live_v, q, None),
                (name+'_live_global_demo_wrist', torch.stack([live_v[:,:,0], v[:,:,1]], 2), live_q, None),
                (name+'_demo_global_live_wrist', torch.stack([v[:,:,0], live_v[:,:,1]], 2), live_q, None)])
            for view, label in enumerate(('global', 'wrist')):
                distance = (ep['visual'][:,view]-live_v[0,-1,view]).square().mean(-1)
                values, indices = distance.topk(3, largest=False)
                nearest.append({'recording': ep['recording'], 'view': label,
                    'nearest_frame_ids': indices.tolist(), 'distances': values.tolist(),
                    'initial_frame_distance': float(distance[4]),
                    'nearest_times_s': ep['time'][indices.cpu()].tolist()})
        results = []
        for name, v, q, target in cases:
            for feedback in (True, False):
                out = model(v, q, torch.tensor([1], device='cuda'), world_feedback=feedback)
                action = denormalize(model.flow_prediction(out))[0].cpu().numpy()
                current = denormalize(q[0,-1]).cpu().numpy()
                delta = action[0]-current
                overshoot = abs(action-np.clip(action, LOW, HIGH))
                horizon, joint = np.unravel_index(np.argmax(overshoot), overshoot.shape)
                result = {'case': name, 'world_feedback': feedback,
                    'max_first_delta': float(abs(delta).max()), 'first_delta': delta.tolist(),
                    'max_domain_overshoot': float(overshoot.max()),
                    'worst_domain_horizon': int(horizon), 'worst_domain_joint_index': int(joint)}
                if target is not None:
                    result['labelled_demo_first_mae'] = float(abs(action[0]-denormalize(target)[0,0].cpu().numpy()).mean())
                results.append(result)
    report = {'scope': 'Unlabelled saved live scene counterfactuals; lower movement is not task success',
        'checkpoint': str(args.checkpoint), 'scene': str(args.scene), 'results': results,
        'nearest_visual_features': nearest, 'robot_commands_sent': False}
    with args.output.open('x') as out:
        json.dump(report, out, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
