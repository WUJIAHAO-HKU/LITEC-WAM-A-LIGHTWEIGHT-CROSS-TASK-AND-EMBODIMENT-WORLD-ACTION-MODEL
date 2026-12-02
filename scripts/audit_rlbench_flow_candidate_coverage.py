#!/usr/bin/env python3
"""Train/validation-only oracle audit of flow action candidate coverage.

The expert action is used strictly for this offline diagnostic, never at runtime.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


def audit(args, model, task: str) -> dict:
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=[task],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    indices = np.linspace(
        0, len(data) - 1, min(args.max_windows, len(data)), dtype=int,
    ).tolist()
    position_std = torch.as_tensor(
        data.normalizer.action_std[:3], device="cuda", dtype=torch.float32,
    )
    base_errors = []
    sample_errors = []
    oracle_errors = []
    sample_to_base = []
    with torch.no_grad():
        for start in range(0, len(indices), args.batch_size):
            samples = [data[i] for i in indices[start:start + args.batch_size]]
            batch = {
                key: torch.stack([sample[key] for sample in samples]).cuda()
                for key, value in samples[0].items()
                if isinstance(value, torch.Tensor)
            }
            target = batch["future_actions"][:, 0, :3]
            base = model.sample_rlbench_actions(
                batch, anchor_weight=1.0,
            )[:, 0, :3]
            base_error = ((base - target) * position_std).norm(dim=-1)
            candidate_errors = [base_error]
            for draw in range(args.draws):
                torch.manual_seed(args.seed + start * 100 + draw)
                candidate = model.sample_rlbench_actions(
                    batch, steps=args.flow_steps,
                    anchor_weight=args.anchor_weight,
                )[:, 0, :3]
                candidate_errors.append(
                    ((candidate - target) * position_std).norm(dim=-1)
                )
                sample_to_base.extend(
                    (((candidate - base) * position_std).norm(dim=-1) * 1000)
                    .cpu().tolist()
                )
            errors = torch.stack(candidate_errors)
            base_errors.extend((base_error * 1000).cpu().tolist())
            sample_errors.extend((errors[1:].mean(dim=0) * 1000).cpu().tolist())
            oracle_errors.extend((errors.min(dim=0).values * 1000).cpu().tolist())
    return {
        "task": task,
        "windows": len(base_errors),
        "draws": args.draws,
        "anchor_weight": args.anchor_weight,
        "base_first_xyz_error_mean_mm": float(np.mean(base_errors)),
        "sample_first_xyz_error_mean_mm": float(np.mean(sample_errors)),
        "oracle_best_including_base_mean_mm": float(np.mean(oracle_errors)),
        "candidate_to_base_distance_mean_mm": float(np.mean(sample_to_base)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--highres-spatial-cache-root", required=True)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--max-windows", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if min(args.max_windows, args.batch_size, args.draws, args.flow_steps) <= 0:
        raise ValueError("audit sizes must be positive")
    torch.set_num_threads(4)
    checkpoint = load_torch(args.adapter)
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    print(json.dumps([audit(args, model, task) for task in args.task], indent=2))


if __name__ == "__main__":
    main()
