"""Offline raw-image/cache parity and input substitution audit. No robot I/O.

Hybrid inputs are diagnostic counterfactuals, never executable actions or labels.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).with_name('local_runtime')))
from train_multitask import load_policy
from so101_wam import normalize, denormalize, SIDES, JOINTS


def read_rgb(path):
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Unreadable observed image: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def encode(model, views, device):
    visual, spatial = [], []
    for images in views:
        x = torch.from_numpy(np.stack([
            cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA) for rgb in images
        ])).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1
        grid = model.backbone.visual.net(x)
        mean = grid.mean((-2, -1))
        visual.append(mean)
        spatial.append((grid-mean[..., None, None]).half().float())
    return torch.stack(visual, 1)[None], torch.stack(spatial, 1)[None]


@torch.inference_mode()
def predict(model, visual, spatial, states):
    out = model(visual, states, torch.tensor([1], device=states.device), spatial=spatial)
    return denormalize(model.flow_prediction(out))[0].cpu().numpy()


def describe(raw, current, target=None):
    low = np.array([-100]*5+[0]+[-100]*5+[0])
    over = np.maximum(np.maximum(low-raw, raw-100), 0)
    names = [s+'/'+j for s in SIDES for j in JOINTS]
    result = {
        'max_overshoot_native': float(over.max()),
        'first_delta_native': dict(zip(names, (raw[0]-current).tolist())),
        'max_first_delta_native': float(np.abs(raw[0]-current).max()),
        'violations': [{'horizon': int(h)+1, 'joint': names[j], 'raw': float(raw[h,j])}
                       for h,j in np.argwhere(over > 0)],
    }
    if target is not None:
        result['demo_action_mae'] = float(np.abs(raw-target).mean())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'shadow', 'data-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--spatial', type=Path)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, saved = load_policy(args.checkpoint, args.device)
    model.eval()
    sample = json.loads((args.shadow/'input_samples.jsonl').read_text().splitlines()[0])
    live_views = [[read_rgb(args.shadow/role/f'{f:06d}.png') for f in sample['frames']]
                  for role in ('global', 'wrist')]
    live_q = np.array([x['native_state'] for x in sample['observations']], dtype=np.float32)
    lv, lp = encode(model, live_views, args.device)
    ls = normalize(torch.tensor(live_q, device=args.device))[None]
    live_raw = predict(model, lv, lp, ls)
    report = {'scope': 'Offline input substitutions, NOT actions to execute or success trials',
              'motor_writes_sent': False, 'checkpoint_step': saved['step'],
              'live': describe(live_raw, live_q[-1]), 'episodes': []}
    cached = torch.load(args.cache, map_location='cpu', weights_only=False) if args.cache else None
    maps = torch.load(args.spatial, map_location='cpu', weights_only=False) if args.spatial else None
    for i, spec in enumerate(saved['task_manifest']['episodes']):
        folder = args.data_root/spec['recording']
        rows = [json.loads(x) for x in (folder/'trajectory.jsonl').read_text().splitlines() if x.strip()]
        meta = json.loads((folder/'metadata.json').read_text())
        assert [meta['camera_mapping'][r] for r in spec['views']] == spec['expected_indices']
        allq = np.array([[r['follower_actual'][s][j] for s in SIDES for j in JOINTS] for r in rows], dtype=np.float32)
        # t=4 is the first genuinely observed five-frame history, without padding.
        t = 4
        views = [[read_rgb(folder/r['images'][role]) for r in rows[:5]] for role in spec['views']]
        dv, dp = encode(model, views, args.device)
        ds = normalize(torch.tensor(allq[:5], device=args.device))[None]
        target = np.array([[r['follower_goal'][s][j] for s in SIDES for j in JOINTS] for r in rows[t:t+8]])
        base_raw = predict(model, dv, dp, ds)
        result = {'recording': spec['recording'], 'views': spec['views'],
                  'state_difference_native': (live_q[-1]-allq[t]).tolist(),
                  'max_state_difference_native': float(np.abs(live_q[-1]-allq[t]).max()),
                  'demo_raw': describe(base_raw, allq[t], target), 'substitutions': {}}
        # Factorial diagnostic: which actual observed input drives the change?
        for name, replace_global, replace_wrist, replace_state in (
            ('demo_images_live_state', False, False, True),
            ('live_global_demo_wrist_demo_state', True, False, False),
            ('demo_global_live_wrist_demo_state', False, True, False),
            ('live_images_demo_state', True, True, False),
            ('live_global_demo_wrist_live_state', True, False, True),
            ('demo_global_live_wrist_live_state', False, True, True),
        ):
            v, sp = dv.clone(), dp.clone()
            for view, change in enumerate((replace_global, replace_wrist)):
                if change:
                    v[:,:,view] = lv[:,:,view]
                    sp[:,:,view] = lp[:,:,view]
            raw = predict(model, v, sp, ls if replace_state else ds)
            result['substitutions'][name] = describe(raw, live_q[-1] if replace_state else allq[t])
        if cached is not None:
            ep = cached['episodes'][i]
            assert ep['recording'] == spec['recording']
            cv = ep['visual'][:5][None].to(args.device)
            cs = ep['state'][:5][None].to(args.device)
            cp = maps['episodes'][i]['spatial'][:5][None].float().to(args.device)
            cr = predict(model, cv, cp, cs)
            result['cache_parity'] = {
                'visual_max_abs': float((cv-dv).abs().max()),
                'spatial_max_abs': float((cp-dp).abs().max()),
                'state_max_abs': float((cs-ds).abs().max()),
                'action_max_abs_native': float(np.abs(cr-base_raw).max()),
                'cached_prediction': describe(cr, allq[t], target),
            }
        report['episodes'].append(result)
        print(json.dumps({'episode':spec['recording'], 'demo_mae':result['demo_raw']['demo_action_mae'],
                          'max_pose_difference':result['max_state_difference_native'],
                          'substitution_overshoots':{k:v['max_overshoot_native'] for k,v in result['substitutions'].items()},
                          'cache_parity': result.get('cache_parity')}, ensure_ascii=True), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
