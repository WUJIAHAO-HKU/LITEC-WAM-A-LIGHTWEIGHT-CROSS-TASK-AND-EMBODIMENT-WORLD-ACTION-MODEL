"""Compare checkpoints on recorded observations only; never import robot drivers.

No action labels exist for these stationary scenes. Predicted displacement is a
diagnostic, NOT prediction error, safety certification, or task success.
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np


def load_scene(scene):
    rows = [json.loads(line) for line in (scene / 'shadow.jsonl').read_text().splitlines() if line.strip()]
    samples = []
    for index, row in enumerate(rows):
        if row['sample'] != index or len(row['observations']) != 5:
            raise ValueError('Unexpected sample numbering or context length')
        if row.get('motor_writes_sent') is not False:
            raise ValueError('Expected a motor-write-free diagnostic recording')
        streams = []
        for role in ('global', 'wrist'):
            frames = []
            for frame in range(index * 5, index * 5 + 5):
                path = scene / role / f'{frame:06d}.png'
                bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError(f'Invalid saved frame: {path}')
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            streams.append(frames)
        states = np.asarray([x['native_state'] for x in row['observations']], dtype=np.float32)
        samples.append((streams, states))
    if not samples:
        raise ValueError('Empty diagnostic recording')
    return samples


def displacement(actions, states):
    delta = actions - states[-1]
    return {
        'first_action_delta_native': delta[0].tolist(),
        'max_first_displacement_native': float(np.abs(delta[0]).max()),
        'max_chunk_displacement_native': float(np.abs(delta).max()),
        'right_elbow_first_delta_native': float(delta[0, 8]),
    }


def rejected_output_diagnostic(policy, streams, states):
    """Inspect rejected tensors for diagnosis only, never turn them into commands."""
    import torch
    from so101_wam import normalize, denormalize, SIDES, JOINTS
    from infer_tape_wam import validate_history, LOW, HIGH
    validate_history(*streams, states)
    with torch.no_grad():
        features = []
        spatial_features = []
        for stream in streams:
            rgb = np.stack([cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA) for x in stream])
            tensor = torch.as_tensor(rgb, device=policy.device).permute(0, 3, 1, 2).float()/127.5-1
            if getattr(policy.model,'model_variant',None)=='spatial_tape_v1':
                grid=policy.model.backbone.visual.net(tensor)
                features.append(grid.mean((-2,-1)))
                spatial_features.append((grid-grid.mean((-2,-1),keepdim=True)).half().float())
            else:
                features.append(policy.model.backbone.visual(tensor))
        visual = torch.stack(features, 1)[None]
        state = normalize(torch.as_tensor(states, device=policy.device))[None]
        extra={'spatial':torch.stack(spatial_features,1)[None]} if spatial_features else {}
        out = policy.model(visual, state, torch.tensor([1], device=policy.device),**extra)
        raw = denormalize(policy.model.flow_prediction(out))[0].cpu().numpy()
    if not np.isfinite(raw).all():
        return {'nonfinite': True}
    overshoot = np.maximum(LOW-raw, raw-HIGH).clip(min=0)
    horizon, joint = np.unravel_index(np.argmax(overshoot), overshoot.shape)
    names = [f'{side}/{joint}' for side in SIDES for joint in JOINTS]
    return {**displacement(raw, states), 'unbounded_diagnostic_only': True,
        'worst_domain_joint': names[joint], 'worst_domain_horizon': int(horizon),
        'worst_domain_raw': float(raw[horizon, joint]),
        'worst_domain_overshoot': float(overshoot[horizon, joint])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--wait-for-study', type=Path,
                   help='Optional training workflow directory; read final checkpoints only after completion')
    p.add_argument('--supervisor-pid', type=int)
    args = p.parse_args()
    if Path(__file__).with_name('DEFER_TAPE_SCENE_AUDITS.json').exists():
        print('DEFERRED: user requested continued training before saved-scene retesting. No inference or robot access performed.', flush=True)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.wait_for_study:
        completion = args.wait_for_study / 'workflow_completed.json'
        deadline = time.monotonic() + 6 * 3600
        while not completion.exists():
            if args.supervisor_pid:
                os.kill(args.supervisor_pid, 0)
            if time.monotonic() > deadline:
                raise TimeoutError('Training dependency did not complete; no model was changed')
            time.sleep(10)
        if json.loads(completion.read_text()).get('failed'):
            raise RuntimeError('Training study failed; inspect logs before auditing final candidates')
    import torch
    from infer_tape_wam import TapeInPolicy
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    samples = load_scene(args.scene)
    reports = []
    for checkpoint in args.checkpoint:
        policy = TapeInPolicy(checkpoint, args.device)
        results = []
        for index, (streams, states) in enumerate(samples):
            try:
                prediction = policy.predict(*streams, states)
                results.append({'sample': index, 'rejected': False,
                    **displacement(prediction['actions'], states),
                    'domain_correction_native': prediction['domain_correction_max_native']})
            except (ValueError, RuntimeError) as exc:
                results.append({'sample': index, 'rejected': True, 'error': str(exc),
                    'rejected_tensor_diagnostic': rejected_output_diagnostic(policy, streams, states)})
        accepted = [r for r in results if not r['rejected']]
        report = {'checkpoint': str(checkpoint), 'step': policy.saved['step'],
            'samples': results, 'rejected_samples': len(results) - len(accepted),
            'max_first_displacement_native': max((r['max_first_displacement_native'] for r in accepted), default=None),
            'mean_first_displacement_native': float(np.mean([r['max_first_displacement_native'] for r in accepted])) if accepted else None}
        reports.append(report)
        print(json.dumps({k: v for k, v in report.items() if k != 'samples'}), flush=True)
        del policy
        gc.collect()
    result = {'scope': 'Saved stationary scene diagnostic, not live camera or action-labelled evaluation',
        'scene': str(args.scene), 'robot_commands_sent': False,
        'real_world_success': 'NOT EVALUATED',
        'interpretation': 'Lower displacement alone can reflect an inactive policy. Check held-out moving and grasping windows separately. No automatic checkpoint promotion.',
        'checkpoints': reports}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)


if __name__ == '__main__':
    main()
