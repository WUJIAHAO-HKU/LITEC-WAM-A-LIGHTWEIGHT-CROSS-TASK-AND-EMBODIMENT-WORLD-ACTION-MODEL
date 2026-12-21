#!/usr/bin/env python3
"""Build one WAM checkpoint by summing near-orthogonal specialist task vectors."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch


BASE = Path("results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt")
SPECIALISTS = (
    Path("results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt"),
    Path("results/phase32_contact_breakthrough/flow_s800_lr1e5/model_final.pt"),
    Path("results/phase37_true_phase_language/full_s300_w4_lr5e6/model_final.pt"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument(
        "--specialist-alphas",
        type=float,
        nargs=len(SPECIALISTS),
        default=None,
        metavar=("PHASE18", "PHASE32_FLOW", "PHASE37"),
        help="Optional per-specialist scales; overrides the shared alpha.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.alpha <= 1.5:
        raise ValueError("alpha must be in (0, 1.5]")
    specialist_alphas = args.specialist_alphas or [args.alpha] * len(SPECIALISTS)
    if any(not 0.0 < value <= 1.5 for value in specialist_alphas):
        raise ValueError("specialist alphas must be in (0, 1.5]")

    base_payload = torch.load(args.root / BASE, map_location="cpu", weights_only=False)
    base_state = base_payload["model"]
    specialist_payloads = [
        torch.load(args.root / path, map_location="cpu", weights_only=False)
        for path in SPECIALISTS
    ]
    for path, payload in zip(SPECIALISTS, specialist_payloads):
        state = payload["model"]
        if list(state) != list(base_state):
            raise RuntimeError(f"state key/order mismatch: {path}")
        for key in base_state:
            if state[key].shape != base_state[key].shape or state[key].dtype != base_state[key].dtype:
                raise RuntimeError(f"tensor contract mismatch: {path}:{key}")

    merged = {}
    changed = 0
    for key, base_tensor in base_state.items():
        if not base_tensor.is_floating_point():
            if any(not torch.equal(payload["model"][key], base_tensor) for payload in specialist_payloads):
                raise RuntimeError(f"non-floating specialist delta is unsupported: {key}")
            merged[key] = base_tensor.clone()
            continue
        work = base_tensor.float().clone()
        for payload, alpha in zip(specialist_payloads, specialist_alphas):
            work.add_(payload["model"][key].float() - base_tensor.float(), alpha=alpha)
        value = work.to(dtype=base_tensor.dtype)
        changed += int(torch.count_nonzero(value != base_tensor))
        merged[key] = value

    output_payload = copy.deepcopy(base_payload)
    output_payload["model"] = merged
    output_payload["schema"] = "sparseroute-wam.unified-task-vector.v1"
    output_payload["mode"] = "unified_task_vector"
    output_payload["phase45_merge"] = {
        "base": str(BASE),
        "specialists": [str(path) for path in SPECIALISTS],
        "alpha": args.alpha,
        "specialist_alphas": specialist_alphas,
        "formula": "base + sum(alpha_i * (specialist_i - base))",
        "changed_parameters": changed,
        "total_parameters": sum(t.numel() for t in merged.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_payload, args.output)
    print({
        "output": str(args.output),
        "alpha": args.alpha,
        "specialist_alphas": specialist_alphas,
        "changed_parameters": changed,
        "parameters": output_payload["phase45_merge"]["total_parameters"],
    })


if __name__ == "__main__":
    main()
