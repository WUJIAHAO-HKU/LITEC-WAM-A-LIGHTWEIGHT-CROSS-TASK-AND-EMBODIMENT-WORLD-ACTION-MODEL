#!/usr/bin/env python3
"""Audit raw EI-WAM gripper outputs on offline-selection episodes only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from sparseroute_wam.data import RLBenchEIWAMDataset
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import build_backbone, load_torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--spatial-cache", type=Path, required=True)
    parser.add_argument("--max-windows", type=int, default=12000)
    args = parser.parse_args()
    checkpoint = load_torch(args.adapter)
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(load_torch(Path(checkpoint["base_checkpoint"]))),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config.get("task_action_rank", 0)),
    ).cuda().eval()
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    dataset = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", max_windows=args.max_windows,
        feature_cache_root=args.feature_cache,
        spatial_cache_root=args.spatial_cache,
        spatial_grid_size=int(config["spatial_grid_size"]),
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    predicted, targets, tasks = [], [], []
    with torch.inference_mode():
        for index, batch in enumerate(loader):
            tensor_batch = {
                name: value.cuda(non_blocking=True) if isinstance(value, torch.Tensor) else value
                for name, value in batch.items()
            }
            output = model.sample_rlbench_actions(
                tensor_batch, steps=12, anchor_weight=1.0,
            )[:, :, 6]
            predicted.append(output.cpu().numpy())
            targets.append(batch["future_actions"][:, :, 6].numpy())
            tasks.extend(str(task) for task in batch["task"])
            if (index + 1) % 25 == 0:
                print(f"audited_batches={index + 1}", flush=True)
    prediction_sequence = np.concatenate(predicted)
    target_sequence = np.concatenate(targets)
    prediction = prediction_sequence[:, 0]
    target = target_sequence[:, 0]
    task_names = np.asarray(tasks)
    print(f"frames={len(prediction)} target_closed_fraction={float(np.mean(target < 0.5)):.4f}")
    for task in sorted(set(tasks)):
        keep = task_names == task
        closed = target[keep] < 0.5
        print(
            f"TASK {task} frames={int(keep.sum())} "
            f"true_closed={float(closed.mean()):.3f} "
            f"pred_q10_q50_q90={np.percentile(prediction[keep], [10, 50, 90]).round(3).tolist()} "
            f"pred_closed_median={float(np.median(prediction[keep][closed])) if closed.any() else None} "
            f"pred_open_median={float(np.median(prediction[keep][~closed])) if (~closed).any() else None}"
        )
    print("THRESHOLD threshold accuracy balanced closed_recall open_recall predicted_closed_fraction")
    for threshold in (-0.5, 0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        pred_closed = prediction < threshold
        true_closed = target < 0.5
        closed_recall = float(np.mean(pred_closed[true_closed]))
        open_recall = float(np.mean(~pred_closed[~true_closed]))
        accuracy = float(np.mean(pred_closed == true_closed))
        print(
            f"THRESHOLD {threshold:.2f} {accuracy:.4f} "
            f"{0.5 * (closed_recall + open_recall):.4f} "
            f"{closed_recall:.4f} {open_recall:.4f} "
            f"{float(np.mean(pred_closed)):.4f}"
        )
    for horizon in range(prediction_sequence.shape[1]):
        pred_closed = prediction_sequence[:, horizon] < 0.0
        true_closed = target_sequence[:, horizon] < 0.5
        print(
            f"HORIZON {horizon} accuracy={float(np.mean(pred_closed == true_closed)):.4f} "
            f"closed_recall={float(np.mean(pred_closed[true_closed])):.4f} "
            f"true_closed_fraction={float(np.mean(true_closed)):.4f} "
            f"pred_closed_fraction={float(np.mean(pred_closed)):.4f}"
        )


if __name__ == "__main__":
    main()
