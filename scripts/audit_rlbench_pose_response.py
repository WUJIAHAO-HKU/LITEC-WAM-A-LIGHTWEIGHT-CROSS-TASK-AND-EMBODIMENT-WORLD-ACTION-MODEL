#!/usr/bin/env python3
"""Measure whether a learned RLBench policy corrects local EE pose deviations.

Uses only the manifest's offline-selection split; no simulator or test labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    parser.add_argument("--highres-spatial-cache", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--max-windows", type=int, default=1600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--perturb-m", type=float, default=0.003)
    parser.add_argument("--history-recenter-max-m", type=float, default=0.0)
    args = parser.parse_args()
    checkpoint = load_torch(args.adapter)
    config = checkpoint["ei_config"]
    if config.get("state_representation") != "ee_pose_gripper":
        raise ValueError("pose-response audit requires EE-pose proprioception")
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(load_torch(Path(checkpoint["base_checkpoint"]))),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        highres_query_grid_size=int(config.get("highres_query_grid_size", 0)),
        task_action_rank=int(config.get("task_action_rank", 0)),
        isolated_action_rank=int(config.get("isolated_action_rank", 0)),
        isolated_action_max_delta=float(config.get("isolated_action_max_delta", 2.0)),
    ).cuda().eval()
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    dataset = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=args.tasks, max_windows=args.max_windows,
        feature_cache_root=args.feature_cache,
        spatial_cache_root=args.spatial_cache,
        spatial_grid_size=int(config["spatial_grid_size"]),
        highres_spatial_cache_root=args.highres_spatial_cache,
        highres_query_grid_size=int(config.get("highres_query_grid_size", 0)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    state_std = torch.tensor(dataset.normalizer.state_std[:3], device="cuda")
    action_std = torch.tensor(dataset.normalizer.action_std[:3], device="cuda")
    mean = torch.tensor(dataset.normalizer.action_mean[:3], device="cuda")
    numerator = denominator = base_abs = counterfactual_abs = recentered_abs = 0.0
    samples = 0
    per_task = {name: {"numerator": 0.0, "denominator": 0.0, "samples": 0}
                for name in checkpoint["tasks"]}
    with torch.inference_mode():
        for batch_index, raw in enumerate(loader):
            batch = {
                key: value.cuda() if isinstance(value, torch.Tensor) else value
                for key, value in raw.items()
            }
            baseline = model.sample_rlbench_actions(batch, anchor_weight=1.0)[:, 0, :3]
            if args.history_recenter_max_m > 0:
                history = batch["robot_state"]
                reference_delta_m = (
                    2 * history[:, -2, :3] - history[:, -3, :3] - history[:, -1, :3]
                ) * state_std
                length = reference_delta_m.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                reference_delta_m = reference_delta_m * (
                    args.history_recenter_max_m / length
                ).clamp(max=1.0)
                recentered_batch = dict(batch)
                recentered_state = history.clone()
                recentered_state[:, -1, :3] += reference_delta_m / state_std
                recentered_batch["robot_state"] = recentered_state
                recentered = model.sample_rlbench_actions(
                    recentered_batch, anchor_weight=1.0
                )[:, 0, :3] + reference_delta_m / action_std
                recentered_abs += float((
                    (recentered - batch["future_actions"][:, 0, :3]) * action_std
                ).abs().sum())
            generator = torch.Generator(device="cuda").manual_seed(20261001 + batch_index)
            delta = torch.randn(baseline.shape, generator=generator, device="cuda") * args.perturb_m
            delta = delta.clamp(-0.008, 0.008)
            perturbed = dict(batch)
            state = batch["robot_state"].clone()
            state[:, -1, :3] += delta / state_std
            perturbed["robot_state"] = state
            corrected = model.sample_rlbench_actions(perturbed, anchor_weight=1.0)[:, 0, :3]
            target = batch["future_actions"][:, 0, :3]
            predicted_change_m = (corrected - baseline) * action_std
            for task_index in torch.unique(batch["task_index"]):
                mask = batch["task_index"] == task_index
                item = per_task[checkpoint["tasks"][int(task_index)]]
                item["numerator"] += float((-predicted_change_m[mask] * delta[mask]).sum())
                item["denominator"] += float((delta[mask] * delta[mask]).sum())
                item["samples"] += int(mask.sum())
            numerator += float((-predicted_change_m * delta).sum())
            denominator += float((delta * delta).sum())
            base_abs += float(((baseline - target) * action_std).abs().sum())
            counterfactual_abs += float(
                ((corrected - target) * action_std + delta).abs().sum()
            )
            samples += len(baseline)
    print({
        "adapter": str(args.adapter), "windows": samples,
        "tasks": args.tasks,
        "counterfactual_displacement_std_mm": args.perturb_m * 1000,
        "ideal_correction_gain": 1.0,
        "measured_correction_gain": numerator / denominator,
        "baseline_xyz_mae_mm": 1000 * base_abs / (samples * 3),
        "history_recenter_xyz_mae_mm": (
            1000 * recentered_abs / (samples * 3)
            if args.history_recenter_max_m > 0 else None
        ),
        "counterfactual_xyz_mae_mm": 1000 * counterfactual_abs / (samples * 3),
        "per_task_correction_gain": {
            name: {"windows": item["samples"],
                   "gain": item["numerator"] / item["denominator"]}
            for name, item in per_task.items() if item["samples"]
        },
    })


if __name__ == "__main__":
    main()
