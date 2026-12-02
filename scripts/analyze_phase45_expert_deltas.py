#!/usr/bin/env python3
"""Audit whether the routed WAM checkpoints can share one backbone."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


CHECKPOINTS = {
    "base": "results/phase9_four_suite_action_route_w0p02_h776_seed20260834/model_final.pt",
    "phase18": "results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt",
    "phase32_full": "results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt",
    "phase32_flow": "results/phase32_contact_breakthrough/flow_s800_lr1e5/model_final.pt",
    "phase33": "results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt",
    "phase36": "results/phase36_interpolation/spatial7_alpha50/model_final.pt",
    "phase37": "results/phase37_true_phase_language/full_s300_w4_lr5e6/model_final.pt",
}


def load_model(path: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return payload, payload["model"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-tensor", type=int, default=4096)
    args = parser.parse_args()

    base_payload, base = load_model(args.root / CHECKPOINTS["base"])
    keys = list(base)
    total_params = sum(t.numel() for t in base.values())
    base_l2_sq = sum(float(t.double().square().sum()) for t in base.values())
    sample_indices: dict[str, torch.Tensor] = {}
    for ordinal, (key, tensor) in enumerate(base.items()):
        count = min(args.samples_per_tensor, tensor.numel())
        generator = torch.Generator().manual_seed(20260831 + ordinal)
        sample_indices[key] = torch.randperm(tensor.numel(), generator=generator)[:count]

    experts: dict[str, dict] = {}
    sketches: dict[str, torch.Tensor] = {"base": torch.zeros(1, dtype=torch.float64)}
    for name, relative_path in CHECKPOINTS.items():
        if name == "base":
            continue
        payload, model = load_model(args.root / relative_path)
        if list(model) != keys:
            raise RuntimeError(f"state-dict key/order mismatch: {name}")
        tensor_rows = []
        sketch_parts = []
        delta_l2_sq = 0.0
        changed = 0
        max_abs = 0.0
        for key in keys:
            source = base[key]
            target = model[key]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise RuntimeError(f"tensor contract mismatch: {name}:{key}")
            delta = target.double() - source.double()
            tensor_l2_sq = float(delta.square().sum())
            delta_l2_sq += tensor_l2_sq
            changed_here = int(torch.count_nonzero(delta))
            changed += changed_here
            tensor_max = float(delta.abs().max()) if delta.numel() else 0.0
            max_abs = max(max_abs, tensor_max)
            indices = sample_indices[key]
            scale = math.sqrt(delta.numel() / indices.numel())
            sketch_parts.append(delta.reshape(-1)[indices] * scale)
            tensor_rows.append(
                {
                    "key": key,
                    "parameters": delta.numel(),
                    "changed_parameters": changed_here,
                    "delta_l2": math.sqrt(tensor_l2_sq),
                    "delta_max_abs": tensor_max,
                }
            )
        sketch = torch.cat(sketch_parts)
        sketches[name] = sketch
        experts[name] = {
            "path": relative_path,
            "steps": payload.get("steps"),
            "mode": payload.get("mode"),
            "parameters": total_params,
            "changed_parameters": changed,
            "changed_fraction": changed / total_params,
            "delta_l2": math.sqrt(delta_l2_sq),
            "base_l2": math.sqrt(base_l2_sq),
            "relative_delta_l2": math.sqrt(delta_l2_sq / base_l2_sq),
            "delta_max_abs": max_abs,
            "top_delta_tensors": sorted(
                tensor_rows, key=lambda row: row["delta_l2"], reverse=True
            )[:16],
        }
        del model, payload

    names = [name for name in CHECKPOINTS if name != "base"]
    pairwise = []
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            a, b = sketches[left], sketches[right]
            cosine = float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30))
            pairwise.append({"left": left, "right": right, "sampled_delta_cosine": cosine})

    result = {
        "schema": "sparseroute-wam.expert-delta-audit.v1",
        "base_checkpoint": CHECKPOINTS["base"],
        "model_parameters": total_params,
        "deployed_checkpoint_count": len(CHECKPOINTS),
        "naive_deployed_parameters": total_params * len(CHECKPOINTS),
        "state_dict_tensors": len(keys),
        "model_config": base_payload["model_config"],
        "experts": experts,
        "pairwise_sampled_delta_cosines": pairwise,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "model_parameters": total_params,
        "naive_deployed_parameters": total_params * len(CHECKPOINTS),
        "relative_delta_l2": {k: round(v["relative_delta_l2"], 8) for k, v in experts.items()},
        "delta_cosine_range": [
            round(min(row["sampled_delta_cosine"] for row in pairwise), 6),
            round(max(row["sampled_delta_cosine"] for row in pairwise), 6),
        ],
        "output": str(args.output),
    }))


if __name__ == "__main__":
    main()
