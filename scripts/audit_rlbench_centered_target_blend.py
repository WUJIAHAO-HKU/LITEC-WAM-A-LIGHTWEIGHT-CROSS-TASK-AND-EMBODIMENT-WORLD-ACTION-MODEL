#!/usr/bin/env python3
"""Select a task-uniform centered-target blend using only validation demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch
from train_rlbench_centered_target_head import CenteredTargetHead, frozen_inputs, frozen_anchor_xyz


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--spatial-cache", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    artifact = load_torch(args.head)
    if artifact["schema"] != "sparseroute-wam.rlbench-centered-target-head.v1" or artifact["test_data_used"] is not False:
        raise ValueError("invalid train-only head checkpoint")
    checkpoint = load_torch(Path(artifact["adapter_checkpoint"]))
    model = make_model(checkpoint, build_backbone(load_torch(Path(checkpoint["base_checkpoint"]))))
    head = CenteredTargetHead(int(artifact["hidden"])).cuda().eval()
    head.load_state_dict(artifact["head"], strict=True)
    config = checkpoint["ei_config"]
    val = RLBenchEIWAMDataset.from_manifest(
        artifact["manifest"], split="val", max_windows=args.max_windows,
        feature_cache_root=args.feature_cache, spatial_cache_root=args.spatial_cache,
        spatial_grid_size=int(config["spatial_grid_size"]),
        highres_spatial_cache_root=args.highres_spatial_cache,
        highres_query_grid_size=int(config["highres_query_grid_size"]),
    )
    loader = DataLoader(val, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    state_std = torch.tensor(val.normalizer.state_std[:3], device="cuda", dtype=torch.float32)
    action_std = torch.tensor(val.normalizer.action_std[:3], device="cuda", dtype=torch.float32)
    weights = (0.0, 0.25, 0.5, 0.75, 1.0)
    totals = {weight: 0.0 for weight in weights}
    by_task: dict[str, dict[float, list[float]]] = {}
    count = 0
    for raw in loader:
        batch = {key: value.cuda(non_blocking=True) if isinstance(value, torch.Tensor) else value
                 for key, value in raw.items()}
        context, masked_base, offset = frozen_inputs(model, batch, state_std, action_std)
        centered = masked_base + head(context) + offset
        original = frozen_anchor_xyz(model, model.encode_rlbench_context(batch), batch["task_index"])
        target = batch["future_actions"][:, 0, :3]
        for weight in weights:
            predicted = original * (1.0 - weight) + centered * weight
            error = ((predicted - target) * action_std).abs().mean(dim=-1) * 1000
            totals[weight] += float(error.sum())
            for task, value in zip(raw["task"], error.cpu().tolist()):
                by_task.setdefault(str(task), {w: [] for w in weights})[weight].append(value)
        count += len(target)
    print(json.dumps({
        "schema": "sparseroute-wam.rlbench-centered-target-blend-audit.v1",
        "source_split": "val_64_to_71",
        "test_data_used": False,
        "head": str(args.head.resolve()),
        "windows": count,
        "overall_xyz_mae_mm": {str(weight): totals[weight] / count for weight in weights},
        "per_task_xyz_mae_mm": {
            task: {str(weight): sum(rows[weight]) / len(rows[weight]) for weight in weights}
            for task, rows in sorted(by_task.items())
        },
    }, indent=2))


if __name__ == "__main__":
    main()
