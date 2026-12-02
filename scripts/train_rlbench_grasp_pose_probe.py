#!/usr/bin/env python3
"""Diagnose whether frozen EI-WAM context can localize a demonstrated grasp.

Only original train episodes 0..63 fit the small head. Episodes 64..71 are
used for model selection; closed-loop gate and sealed test are not loaded.
The probe is not an online controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import load_torch


def make_examples(data: RLBenchEIWAMDataset, model: nn.Module):
    first_close = {}
    for position, episode in enumerate(data.episodes):
        if episode.episode_index >= 1000:
            continue
        gripper = np.load(episode.path / "actions.npy", mmap_mode="r")[:, 6]
        found = np.flatnonzero(gripper < 0.5)
        if len(found):
            pose = np.load(episode.path / "ee_pose.npy", mmap_mode="r")
            first_close[position] = (int(found[0]),
                                     np.asarray(pose[found[0], :3], np.float32))
    selected = [
        (index, window.episode_index, window.timestep)
        for index, window in enumerate(data.windows)
        if window.episode_index in first_close
        and window.timestep <= first_close[window.episode_index][0]
    ]
    if not selected:
        raise ValueError("no pre-grasp windows")
    features, targets, phases, origins = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(selected), 32):
            subset = selected[start:start + 32]
            rows = [data[index] for index, _, _ in subset]
            batch = {
                key: torch.stack([row[key] for row in rows]).cuda()
                for key, value in rows[0].items()
                if isinstance(value, torch.Tensor)
            }
            features.append(model.encode_rlbench_context(batch).float().cpu())
            for _, episode_position, timestep in subset:
                close_step, grasp = first_close[episode_position]
                targets.append(grasp)
                phases.append("initial" if timestep <= 4 else
                              "late" if close_step - timestep <= 16 else "middle")
                origins.append(data.episodes[episode_position].episode_index)
    return (torch.cat(features), torch.from_numpy(np.stack(targets)),
            np.asarray(phases), np.asarray(origins))


def evaluate(head, examples, mean, std):
    features, targets, phases, origins = examples
    with torch.no_grad():
        predicted = head(features.cuda()).cpu() * std + mean
    error = (predicted - targets).norm(dim=-1).numpy() * 1000
    result = {"all_mean_mm": float(error.mean()),
              "all_p90_mm": float(np.quantile(error, 0.9)),
              "episodes": int(len(np.unique(origins))), "windows": len(error)}
    for phase in ("initial", "middle", "late"):
        selected = phases == phase
        if selected.any():
            result[phase + "_mean_mm"] = float(error[selected].mean())
            result[phase + "_count"] = int(selected.sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--phase-balanced", action="store_true",
                        help="Sample initial, middle and late pre-grasp states equally.")
    args = parser.parse_args()
    torch.manual_seed(20260913)
    torch.set_num_threads(4)
    checkpoint = load_torch(args.adapter)
    grid = int(checkpoint["ei_config"]["highres_query_grid_size"])
    model = policy(args.base_checkpoint, checkpoint, torch.device("cuda"))
    kwargs = dict(feature_cache_root=args.feature_cache_root,
                  spatial_cache_root=args.spatial_cache_root,
                  spatial_grid_size=16,
                  highres_spatial_cache_root=args.highres_spatial_cache_root,
                  highres_query_grid_size=grid)
    train_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=["pick_and_lift"], **kwargs)
    val_data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=["pick_and_lift"], **kwargs)
    train = make_examples(train_data, model)
    val = make_examples(val_data, model)
    del model
    torch.cuda.empty_cache()
    mean = train[1].mean(dim=0)
    std = train[1].std(dim=0).clamp_min(0.01)
    constant = (val[1] - mean).norm(dim=-1).numpy() * 1000
    head = nn.Sequential(nn.LayerNorm(train[0].shape[1]),
                         nn.Linear(train[0].shape[1], 128), nn.SiLU(),
                         nn.Linear(128, 3)).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001,
                                  weight_decay=0.0001)
    features = train[0].cuda()
    targets = ((train[1] - mean) / std).cuda()
    phase_groups = [
        torch.as_tensor(np.flatnonzero(train[2] == phase), device="cuda")
        for phase in ("initial", "middle", "late")
    ]
    if args.phase_balanced and any(len(group) == 0 for group in phase_groups):
        raise ValueError("phase-balanced training needs all three phases")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best = float("inf")
    for step in range(1, args.steps + 1):
        indices = (
            torch.cat([
                group[torch.randint(len(group), (count,), device="cuda")]
                for group, count in zip(phase_groups, (44, 42, 42))
            ]) if args.phase_balanced else
            torch.randint(len(features), (128,), device="cuda")
        )
        prediction = head(features[indices])
        loss = (prediction - targets[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            report = {"step": step, "train_loss": float(loss.detach()),
                      "validation": evaluate(head, val, mean, std)}
            history.append(report)
            print(json.dumps(report), flush=True)
            selection_metric = ("initial_mean_mm" if args.phase_balanced
                                else "all_mean_mm")
            if report["validation"][selection_metric] < best:
                best = report["validation"][selection_metric]
                torch.save({"schema": "eiwam.rlbench.grasp-pose-probe.v1",
                            "source_split": "train_0_to_63",
                            "selection_split": "offline_64_to_71",
                            "action_policy": False, "task": "pick_and_lift",
                            "phase_balanced": args.phase_balanced,
                            "selection_metric": selection_metric,
                            "head": {key: value.detach().cpu()
                                     for key, value in head.state_dict().items()},
                            "mean": mean, "std": std},
                           args.output_dir / "grasp_pose_probe_best.pt")
    (args.output_dir / "summary.json").write_text(json.dumps({
        "schema": "eiwam.rlbench.grasp-pose-probe-summary.v1",
        "train_windows": len(train[0]), "selection_windows": len(val[0]),
        "constant_mean_baseline_mm": float(constant.mean()),
        "selection_metric": ("initial_mean_mm" if args.phase_balanced
                             else "all_mean_mm"),
        "train_phase_counts": {
            phase: int(len(group)) for phase, group in zip(
                ("initial", "middle", "late"), phase_groups)
        },
        "best_selection_mean_mm": best, "history": history,
        "test_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
