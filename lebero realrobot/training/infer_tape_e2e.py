"""Read-only inference for raw-RGB fine-tuned task candidates. NO robot imports.

This deliberately does not register a candidate with a camera/serial controller.
Full-demonstration fit results must never be reported as held-out validation.
"""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
from infer_tape_temporal import TimestampedTapeInference
from tape_e2e import forward_rgb


def load_candidate(checkpoint, device='cpu', parent_override=None, base_override=None):
    pack = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if pack.get('schema') != 'tape_e2e_raw_rgb_v1_NOT_DEPLOYABLE' or pack.get('execution_authorized') is not False:
        raise ValueError('Expected explicitly non-deployable raw-RGB candidate')
    parent = TimestampedTapeInference(parent_override or pack['parent'], device=device, base_override=base_override)
    parent.model.load_state_dict(pack['model'], strict=True)
    from bounded_action import configure_action_bound
    configure_action_bound(parent.model.base,pack.get('action_parameterization'))
    parent.model.eval().requires_grad_(False)
    return parent.model, pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'input', 'rgb', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=6)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(1)
    model, pack = load_candidate(a.checkpoint, a.device, a.parent, a.base)
    frozen_inputs = torch.load(a.input, map_location='cpu', weights_only=False)
    _, state, task, _, timing = [v.to(a.device) for v in frozen_inputs['inputs']]
    images = torch.load(a.rgb, map_location='cpu', weights_only=False)['rgb']
    rgb = torch.as_tensor(np.stack([cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA) for im in images]), device=a.device)
    rgb = rgb.permute(0, 3, 1, 2).reshape(1, 5, 2, 3, 64, 64)
    scale = state.new_tensor([100] * 5 + [50] + [100] * 5 + [50])
    offset = state.new_tensor([0] * 5 + [50] + [0] * 5 + [50])
    times = []
    with torch.inference_mode():
        for i in range(60):
            if a.device.startswith('cuda'):
                torch.cuda.synchronize()
            start = time.perf_counter()
            pred, out, visual = forward_rgb(model, rgb, state, task, timing)
            actions = (pred * scale + offset).cpu().numpy()
            if a.device.startswith('cuda'):
                torch.cuda.synchronize()
            if i >= 10:
                times.append((time.perf_counter() - start) * 1000)
        paired = model.base.world(visual, state, task, pred, out['context'])
    if not np.isfinite(actions).all():
        raise ValueError('Nonfinite action proposal')
    report = dict(checkpoint=str(a.checkpoint), variant=pack['variant'], step=pack['step'],
                  saved_observation_recording='trajectory_20260919_154233', saved_observation_pair=frozen_inputs['pair'],
                  action_chunk_native=actions[0].tolist(), measured_pose_native=(state[:, -1] * scale + offset).cpu().tolist(),
                  max_domain_overshoot_native=float(((pred.abs() - 1).clamp_min(0) * scale).max()),
                  latency_ms=dict(median=float(np.median(times)), p95=float(np.quantile(times, .95))),
                  latency_scope='Saved pre-resized RGB in memory; CNN+policy+output transfer. Excludes live acquisition, JPEG/resize and robot execution.',
                  returned_future_conditioned_on_final_proposed_action=True,
                  paired_next_state_native=(paired['next_state'] * scale + offset).cpu().tolist(),
                  robot_commands_sent=False, execution_authorized=False,
                  warning='Proposal diagnostic on saved frames, not live scene and not physical success.')
    a.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('variant', 'step', 'latency_ms', 'max_domain_overshoot_native')}))


if __name__ == '__main__':
    main()
