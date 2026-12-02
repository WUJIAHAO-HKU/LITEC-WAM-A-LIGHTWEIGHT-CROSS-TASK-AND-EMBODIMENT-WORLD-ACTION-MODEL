#!/usr/bin/env python3
"""Fit a tiny learned blend of frozen EI-WAM action and frozen local waypoint.

All fitted weights use train episodes 0..63 and train-only on-policy recovery.
Clean selection episodes 64..71 plus separate train-source recovery trajectories
select the checkpoint. A late Pick trajectory is audited only after selection.
No task-specific contact threshold, test state, or trajectory replay is used.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


TASKS = ["pick_and_lift", "slide_cabinet_open", "open_box", "close_box", "toilet_seat_up"]


def split_indices(data: RLBenchEIWAMDataset, *, source: str, limit: int,
                  partition: str) -> list[int]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, window in enumerate(data.windows):
        episode = data.episodes[window.episode_index]
        recovery = episode.min_training_timestep > 0
        if recovery != (source == "recovery"):
            continue
        origin = ((episode.episode_index - 3000) // 16 if recovery
                  else episode.episode_index)
        # Pick late source trajectories 4..7 remain external to this mixer.
        if episode.task == "pick_and_lift" and origin in {4, 5, 6, 7}:
            continue
        if recovery and (origin % 4 == 3) != (partition == "recovery_selection"):
            continue
        groups[episode.task].append(index)
    chosen = []
    for _, available in sorted(groups.items()):
        count = min(limit, len(available))
        chosen.extend(available[int(i)] for i in np.linspace(
            0, len(available) - 1, count, dtype=int))
    return chosen


def get_features(data: RLBenchEIWAMDataset, indices: list[int], model: nn.Module,
                 waypoint: nn.Module, batch_size: int) -> dict:
    contexts, base_actions, waypoint_steps, targets, tasks = [], [], [], [], []
    keys = ("context_visual", "context_rgb", "context_wrist", "robot_state",
            "task_index", "context_spatial", "context_highres_spatial")
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            samples = [data[index] for index in indices[start:start + batch_size]]
            batch = {key: torch.stack([sample[key] for sample in samples]).cuda()
                     for key in keys if key in samples[0]}
            context = model.encode_rlbench_context(batch).float()
            normalized = model.sample_rlbench_actions(batch, anchor_weight=1.0)[:, 0].cpu().numpy()
            target_normalized = torch.stack([sample["future_actions"][0]
                                             for sample in samples]).numpy()
            base = data.normalizer.denormalize_actions(normalized)[:, :3]
            target = data.normalizer.denormalize_actions(target_normalized)[:, :3]
            step = (waypoint(context) * 0.1 / 16.0).cpu().numpy()
            contexts.append(context.cpu())
            base_actions.append(torch.from_numpy(base.copy()))
            waypoint_steps.append(torch.from_numpy(step.copy()))
            targets.append(torch.from_numpy(target.copy()))
            tasks.extend(sample["task"] for sample in samples)
    if not contexts:
        raise ValueError("empty mixer feature split")
    return {"context": torch.cat(contexts), "base": torch.cat(base_actions),
            "waypoint": torch.cat(waypoint_steps), "target": torch.cat(targets),
            "tasks": tasks}


def prepared(features: dict, device: torch.device) -> dict:
    result = {name: features[name].to(device) for name in
              ("context", "base", "waypoint", "target")}
    result["input"] = torch.cat((result["context"], result["base"],
                                 result["waypoint"]), dim=-1)
    result["tasks"] = features["tasks"]
    return result


def metrics(mixer: nn.Module, data: dict) -> dict:
    with torch.inference_mode():
        alpha = torch.sigmoid(mixer(data["input"])).reshape(-1)
        action = data["base"] + alpha.unsqueeze(-1) * (
            data["waypoint"] - data["base"])
        error = (action - data["target"]).norm(dim=-1).cpu().numpy() * 1000
        base_error = (data["base"] - data["target"]).norm(dim=-1).cpu().numpy() * 1000
        alpha = alpha.cpu().numpy()
    result = {}
    for task in sorted(set(data["tasks"])):
        chosen = np.asarray([name == task for name in data["tasks"]])
        result[task] = {"windows": int(chosen.sum()),
                        "action_xyz_mean_mm": round(float(error[chosen].mean()), 4),
                        "base_xyz_mean_mm": round(float(base_error[chosen].mean()), 4),
                        "alpha_mean": round(float(alpha[chosen].mean()), 4),
                        "alpha_p90": round(float(np.quantile(alpha[chosen], 0.9)), 4)}
    return result


def macro(report: dict, key: str) -> float:
    return float(np.mean([item[key] for item in report.values()]))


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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-task-original", type=int, default=192)
    parser.add_argument("--per-task-recovery", type=int, default=192)
    parser.add_argument("--per-task-selection", type=int, default=64)
    parser.add_argument("--per-task-recovery-selection", type=int, default=64)
    parser.add_argument("--late-windows", type=int, default=128)
    parser.add_argument("--feature-batch-size", type=int, default=16)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if min(args.per_task_original, args.per_task_recovery, args.per_task_selection,
           args.per_task_recovery_selection, args.late_windows,
           args.feature_batch_size, args.train_batch_size, args.steps) < 1:
        raise ValueError("count arguments must be positive")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    checkpoint = load_torch(args.adapter)
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    probe_checkpoint = load_torch(args.waypoint_probe)
    if probe_checkpoint.get("schema") != "sparseroute-wam.rlbench-local-waypoint-probe.v1":
        raise ValueError("invalid learned waypoint checkpoint")
    width = int(probe_checkpoint["state_dict"]["1.weight"].shape[0])
    waypoint = nn.Sequential(nn.LayerNorm(model.hidden), nn.Linear(model.hidden, width),
                             nn.SiLU(), nn.Linear(width, 3)).cuda().eval()
    waypoint.load_state_dict(probe_checkpoint["state_dict"], strict=True)
    for parameter in waypoint.parameters():
        parameter.requires_grad_(False)
    data_args = dict(feature_cache_root=args.feature_cache_root,
                     spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
                     highres_spatial_cache_root=args.highres_spatial_cache_root,
                     highres_query_grid_size=int(checkpoint["ei_config"].get("highres_query_grid_size", 0)))
    train = RLBenchEIWAMDataset.from_manifest(args.manifest, split="train",
                                               tasks=TASKS, **data_args)
    clean = RLBenchEIWAMDataset.from_manifest(args.manifest, split="val",
                                               tasks=TASKS, **data_args)
    late = RLBenchEIWAMDataset.from_manifest(args.late_holdout_manifest,
                                              split="train", tasks=["pick_and_lift"],
                                              **data_args)
    original = get_features(train, split_indices(
        train, source="original", limit=args.per_task_original,
        partition="train"), model, waypoint, args.feature_batch_size)
    recovery = get_features(train, split_indices(
        train, source="recovery", limit=args.per_task_recovery,
        partition="train"), model, waypoint, args.feature_batch_size)
    recovery_selection = get_features(train, split_indices(
        train, source="recovery", limit=args.per_task_recovery_selection,
        partition="recovery_selection"), model, waypoint, args.feature_batch_size)
    clean_selection = get_features(clean, split_indices(
        clean, source="original", limit=args.per_task_selection,
        partition="train"), model, waypoint, args.feature_batch_size)
    late_ids = [i for i, window in enumerate(late.windows)
                if late.episodes[window.episode_index].min_training_timestep > 0
                and 4 <= (late.episodes[window.episode_index].episode_index - 3000) // 16 <= 7]
    if len(late_ids) > args.late_windows:
        late_ids = [late_ids[int(i)] for i in np.linspace(
            0, len(late_ids) - 1, args.late_windows, dtype=int)]
    late_features = get_features(late, late_ids, model, waypoint,
                                 args.feature_batch_size)
    del model, waypoint
    torch.cuda.empty_cache()
    device = torch.device("cuda")
    train_parts = [prepared(original, device), prepared(recovery, device)]
    joined = {key: torch.cat([part[key] for part in train_parts])
              for key in ("input", "base", "waypoint", "target")}
    train_groups = [f"{task}/original" for task in original["tasks"]] + [
        f"{task}/recovery" for task in recovery["tasks"]]
    counts = Counter(train_groups)
    weights = torch.tensor([1.0 / counts[group] for group in train_groups],
                           device=device)
    clean_selection = prepared(clean_selection, device)
    recovery_selection = prepared(recovery_selection, device)
    late_features = prepared(late_features, device)
    width = joined["input"].shape[1]
    mixer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64),
                          nn.SiLU(), nn.Linear(64, 1)).to(device)
    nn.init.zeros_(mixer[-1].weight)
    nn.init.constant_(mixer[-1].bias, -2.0)
    optimizer = torch.optim.AdamW(mixer.parameters(), lr=3e-4,
                                  weight_decay=1e-4)
    args.out.mkdir(parents=True, exist_ok=True)
    best_score, best_step = float("inf"), 0
    history = []
    for step in range(1, args.steps + 1):
        choice = torch.multinomial(weights, args.train_batch_size, replacement=True)
        alpha = torch.sigmoid(mixer(joined["input"][choice])).reshape(-1)
        action = joined["base"][choice] + alpha.unsqueeze(-1) * (
            joined["waypoint"][choice] - joined["base"][choice])
        regression = F.smooth_l1_loss(action * 1000.0,
                                      joined["target"][choice] * 1000.0)
        original_mask = choice < len(original["tasks"])
        regularizer = (alpha[original_mask].mean()
                       if bool(original_mask.any()) else alpha.new_zeros(()))
        loss = regression + 0.1 * regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            clean_metrics = metrics(mixer, clean_selection)
            recovery_metrics = metrics(mixer, recovery_selection)
            score = macro(clean_metrics, "action_xyz_mean_mm") + macro(
                recovery_metrics, "action_xyz_mean_mm")
            entry = {"step": step, "train_loss": round(float(loss), 4),
                     "clean_macro_mm": round(macro(clean_metrics,
                                                    "action_xyz_mean_mm"), 4),
                     "recovery_macro_mm": round(macro(recovery_metrics,
                                                       "action_xyz_mean_mm"), 4),
                     "selection_score": round(score, 4)}
            history.append(entry)
            if score < best_score:
                best_score, best_step = score, step
                torch.save({"schema": "sparseroute-wam.rlbench-waypoint-action-mixer.v1",
                            "state_dict": {key: value.detach().cpu()
                                           for key, value in mixer.state_dict().items()},
                            "waypoint_probe": probe_checkpoint,
                            "training_manifest": str(args.manifest),
                            "selection_step": step,
                            "tasks": TASKS,
                            "external_pick_origins": [4, 5, 6, 7]},
                           args.out / "mixer_best.pt")
            print(json.dumps(entry), flush=True)
    best = load_torch(args.out / "mixer_best.pt")
    mixer.load_state_dict(best["state_dict"])
    clean_metrics = metrics(mixer, clean_selection)
    recovery_metrics = metrics(mixer, recovery_selection)
    late_metrics = metrics(mixer, late_features)
    report = {
        "schema": "sparseroute-wam.rlbench-waypoint-action-mixer-audit.v1",
        "best_step": best_step,
        "mixer_parameters": sum(parameter.numel() for parameter in mixer.parameters()),
        "clean_selection": clean_metrics,
        "train_source_recovery_selection": recovery_metrics,
        "external_late_pick_trajectory": late_metrics,
        "baseline_clean_macro_mm": macro(clean_metrics, "base_xyz_mean_mm"),
        "baseline_recovery_macro_mm": macro(recovery_metrics, "base_xyz_mean_mm"),
        "history": history,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
