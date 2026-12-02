#!/usr/bin/env python3
"""Read-only action diagnostic for a frozen learned 16-step waypoint.

Blend strength is selected only on local selection episodes 64..71. The late
train-source on-policy trajectory is reported afterwards and never tuned on.
This does not replace the deployed WAM or use RLBench privileged test labels.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


def sample_indices(data: RLBenchEIWAMDataset, *, recovery: bool,
                   per_task: int, origins: set[int] | None = None) -> list[int]:
    by_task: dict[str, list[int]] = defaultdict(list)
    for index, window in enumerate(data.windows):
        episode = data.episodes[window.episode_index]
        if (episode.min_training_timestep > 0) != recovery:
            continue
        if origins is not None:
            origin = (episode.episode_index - 3000) // 16
            if origin not in origins:
                continue
        by_task[episode.task].append(index)
    chosen = []
    for _, available in sorted(by_task.items()):
        count = min(per_task, len(available))
        chosen.extend(available[int(i)] for i in np.linspace(
            0, len(available) - 1, count, dtype=int))
    return chosen


def predictions(data: RLBenchEIWAMDataset, indices: list[int], model: nn.Module,
                probe: nn.Module, batch_size: int) -> dict[str, list[np.ndarray]]:
    results: dict[str, list[np.ndarray]] = defaultdict(list)
    keys = ("context_visual", "context_rgb", "context_wrist", "robot_state",
            "task_index", "context_spatial", "context_highres_spatial")
    with torch.inference_mode():
        for offset in range(0, len(indices), batch_size):
            samples = [data[index] for index in indices[offset:offset + batch_size]]
            batch = {key: torch.stack([sample[key] for sample in samples]).cuda()
                     for key in keys if key in samples[0]}
            base = model.sample_rlbench_actions(batch, anchor_weight=1.0)[:, 0].cpu().numpy()
            context = model.encode_rlbench_context(batch)
            waypoint = (probe(context.float()) * 0.1).cpu().numpy()
            target = torch.stack([sample["future_actions"][0] for sample in samples]).numpy()
            base = data.normalizer.denormalize_actions(base)
            target = data.normalizer.denormalize_actions(target)
            for row, sample in enumerate(samples):
                results[sample["task"]].append(np.stack((base[row, :3],
                                                         waypoint[row] / 16.0,
                                                         target[row, :3])))
    return {task: np.stack(rows) for task, rows in results.items()}


def error_table(groups: dict[str, np.ndarray], alphas: list[float]) -> dict:
    output = {}
    for task, array in sorted(groups.items()):
        base, waypoint_step, target = array[:, 0], array[:, 1], array[:, 2]
        rows = []
        for alpha in alphas:
            action = base * (1.0 - alpha) + waypoint_step * alpha
            error = np.linalg.norm(action - target, axis=-1) * 1000.0
            rows.append({"alpha": alpha, "xyz_mean_mm": round(float(error.mean()), 4),
                         "xyz_p90_mm": round(float(np.quantile(error, 0.9)), 4)})
        output[task] = {"windows": len(array), "by_alpha": rows}
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--late-holdout-manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--waypoint-probe", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--per-task-selection", type=int, default=64)
    parser.add_argument("--late-windows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = load_torch(args.adapter)
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    waypoint_checkpoint = load_torch(args.waypoint_probe)
    if (waypoint_checkpoint.get("schema") != "sparseroute-wam.rlbench-local-waypoint-probe.v1"
            or waypoint_checkpoint.get("horizon") != 16):
        raise ValueError("invalid frozen 16-step waypoint probe")
    width = int(waypoint_checkpoint["state_dict"]["1.weight"].shape[0])
    probe = nn.Sequential(nn.LayerNorm(model.hidden), nn.Linear(model.hidden, width),
                          nn.SiLU(), nn.Linear(width, 3)).cuda().eval()
    probe.load_state_dict(waypoint_checkpoint["state_dict"], strict=True)
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    dataset_args = dict(feature_cache_root=args.feature_cache_root,
                        spatial_cache_root=args.spatial_cache_root,
                        spatial_grid_size=16,
                        highres_spatial_cache_root=args.highres_spatial_cache_root,
                        highres_query_grid_size=int(checkpoint["ei_config"].get("highres_query_grid_size", 0)))
    selection = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=args.tasks, **dataset_args)
    late = RLBenchEIWAMDataset.from_manifest(
        args.late_holdout_manifest, split="train", tasks=["pick_and_lift"],
        **dataset_args)
    selection_groups = predictions(selection, sample_indices(
        selection, recovery=False, per_task=args.per_task_selection), model,
        probe, args.batch_size)
    late_groups = predictions(late, sample_indices(
        late, recovery=True, per_task=args.late_windows,
        origins={4, 5, 6, 7}), model, probe, args.batch_size)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    selection_table = error_table(selection_groups, alphas)
    macro_scores = {alpha: float(np.mean([
        task["by_alpha"][i]["xyz_mean_mm"]
        for task in selection_table.values()])) for i, alpha in enumerate(alphas)}
    chosen_alpha = min(macro_scores, key=macro_scores.get)
    report = {"schema": "sparseroute-wam.rlbench-waypoint-action-blend-audit.v1",
              "frozen_wam": True, "frozen_waypoint_probe": True,
              "selection_macro_mean_mm_by_alpha": macro_scores,
              "selection_chosen_alpha": chosen_alpha,
              "selection": selection_table,
              "late_trajectory_holdout": error_table(late_groups, alphas)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
