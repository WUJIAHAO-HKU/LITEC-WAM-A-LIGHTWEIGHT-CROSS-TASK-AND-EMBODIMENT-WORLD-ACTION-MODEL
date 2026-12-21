#!/usr/bin/env python3
"""Compare RGB spatial resolutions on untouched offline-selection episodes."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import load_torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--task", default="pick_and_lift")
    parser.add_argument("--max-windows", type=int, default=128)
    parser.add_argument("--variant", nargs=3, action="append", required=True,
                        metavar=("NAME", "CHECKPOINT", "HIGHRES_CACHE"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = {}
    for name, checkpoint_path, highres_cache in args.variant:
        checkpoint = load_torch(checkpoint_path)
        grid = int(checkpoint["ei_config"]["highres_query_grid_size"])
        data = RLBenchEIWAMDataset.from_manifest(
            args.manifest, split="val", tasks=[args.task],
            feature_cache_root=args.feature_cache_root,
            spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
            highres_spatial_cache_root=highres_cache,
            highres_query_grid_size=grid,
        )
        indices = np.linspace(0, len(data) - 1,
                              min(len(data), args.max_windows), dtype=int)
        model = policy(args.base_checkpoint, checkpoint, torch.device("cuda"))
        errors = []
        gripper_correct = []
        with torch.no_grad():
            for start in range(0, len(indices), 16):
                samples = [data[int(i)] for i in indices[start:start + 16]]
                batch = {
                    key: torch.stack([row[key] for row in samples]).cuda()
                    for key, value in samples[0].items()
                    if isinstance(value, torch.Tensor)
                }
                predicted = model.sample_rlbench_actions(
                    batch, anchor_weight=1.0,
                )[:, 0].cpu().numpy()
                target = batch["future_actions"][:, 0].cpu().numpy()
                predicted = data.normalizer.denormalize_actions(predicted)
                target = data.normalizer.denormalize_actions(target)
                errors.extend(np.linalg.norm(
                    predicted[:, :3] - target[:, :3], axis=1,
                ).tolist())
                gripper_correct.extend(
                    ((predicted[:, 6] < 0.0) == (target[:, 6] < 0.5)).tolist()
                )
        values = np.asarray(errors)
        output[name] = {
            "split": "offline_selection_64_to_71",
            "test_used": False,
            "grid_size": grid,
            "windows": len(values),
            "first_xyz_error_mean_mm": float(values.mean() * 1000),
            "first_xyz_error_p90_mm": float(np.quantile(values, 0.9) * 1000),
            "gripper_class_accuracy": float(np.mean(gripper_correct)),
        }
        del model, data
        torch.cuda.empty_cache()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
