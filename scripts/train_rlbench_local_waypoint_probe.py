#!/usr/bin/env python3
"""Train a tiny local-waypoint probe on frozen EI-WAM RLBench contexts.

This is a diagnostic candidate, not an action policy. Only train-source demos
fit weights; selection episodes 64..71 pick the checkpoint. A separate late
on-policy trajectory is audited once after selection, never used for fitting.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


def chosen_indices(data: RLBenchEIWAMDataset, *, source: str,
                   per_task: int, horizon: int, heldout_pick_origins: set[int],
                   handoff_window_steps: int) -> list[int]:
    by_group: dict[str, list[int]] = defaultdict(list)
    for index, window in enumerate(data.windows):
        episode = data.episodes[window.episode_index]
        recovery = episode.min_training_timestep > 0
        if (source == "recovery") != recovery or window.timestep + horizon >= episode.frames:
            continue
        origin = ((episode.episode_index - 3000) // 16 if recovery
                  else episode.episode_index)
        if episode.task == "pick_and_lift" and origin in heldout_pick_origins:
            continue
        by_group[episode.task].append(index)
    result = []
    for task, available in sorted(by_group.items()):
        count = min(len(available), per_task)
        if count:
            mandatory = ([index for index in available
                          if data.windows[index].timestep - data.episodes[
                              data.windows[index].episode_index].min_training_timestep
                          < handoff_window_steps] if source == "recovery" else [])
            if len(mandatory) > count:
                # Keep coverage across episodes when the per-task cap is small.
                mandatory = [mandatory[int(i)] for i in np.linspace(
                    0, len(mandatory) - 1, count, dtype=int)]
            remaining = [index for index in available if index not in set(mandatory)]
            fill = min(len(remaining), count - len(mandatory))
            result.extend(mandatory)
            if fill:
                result.extend(remaining[int(i)] for i in np.linspace(
                    0, len(remaining) - 1, fill, dtype=int))
    return result


def handoff_indices(data: RLBenchEIWAMDataset, *, origins: set[int],
                    horizon: int, handoff_window_steps: int) -> list[int]:
    return [index for index, window in enumerate(data.windows)
            if (episode := data.episodes[window.episode_index]).min_training_timestep > 0
            and (episode.episode_index - 3000) // 16 in origins
            and 0 <= window.timestep - episode.min_training_timestep < handoff_window_steps
            and window.timestep + horizon < episode.frames]


def encode(data: RLBenchEIWAMDataset, indices: list[int], model: nn.Module,
           horizon: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor,
                                                  torch.Tensor, list[str]]:
    if not indices:
        raise ValueError("no valid windows")
    contexts, targets, terminal, task_names = [], [], [], []
    pose_cache: dict[int, np.ndarray] = {}
    context_keys = ("context_visual", "context_rgb", "context_wrist",
                    "robot_state", "task_index", "context_spatial",
                    "context_highres_spatial")
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]
            samples = [data[index] for index in batch_indices]
            batch = {
                key: torch.stack([sample[key] for sample in samples]).cuda()
                for key in context_keys if key in samples[0]
            }
            contexts.append(model.encode_rlbench_context(batch).float().cpu())
            for index in batch_indices:
                window = data.windows[index]
                episode = data.episodes[window.episode_index]
                if window.episode_index not in pose_cache:
                    pose_cache[window.episode_index] = np.load(
                        episode.path / "ee_pose.npy", mmap_mode="r")
                xyz = pose_cache[window.episode_index][:, :3]
                timestep = window.timestep
                targets.append(np.asarray(xyz[timestep + horizon] - xyz[timestep],
                                          dtype=np.float32))
                terminal.append(np.asarray(xyz[-1] - xyz[timestep], dtype=np.float32))
                task_names.append(episode.task)
    return (torch.cat(contexts), torch.from_numpy(np.stack(targets)),
            torch.from_numpy(np.stack(terminal)), task_names)


def evaluate(probe: nn.Module, encoded: tuple[torch.Tensor, torch.Tensor,
                                             torch.Tensor, list[str]]) -> dict:
    context, target, terminal, names = encoded
    with torch.inference_mode():
        predicted = probe(context.cuda()).cpu() * 0.1
    errors = (predicted - target).norm(dim=-1).numpy() * 1000
    pred_cos = F.cosine_similarity(predicted, target, dim=-1).numpy()
    terminal_cos = F.cosine_similarity(terminal, target, dim=-1).numpy()
    result = {}
    for task in sorted(set(names)):
        selected = np.asarray([name == task for name in names])
        result[task] = {
            "windows": int(selected.sum()),
            "waypoint_l2_mean_mm": round(float(errors[selected].mean()), 3),
            "waypoint_l2_median_mm": round(float(np.median(errors[selected])), 3),
            "predicted_local_direction_cosine": round(float(pred_cos[selected].mean()), 4),
            "terminal_direction_cosine": round(float(terminal_cos[selected].mean()), 4),
            "predicted_opposite_fraction": round(float((pred_cos[selected] < 0).mean()), 4),
            "terminal_opposite_fraction": round(float((terminal_cos[selected] < 0).mean()), 4),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--late-holdout-manifest", type=Path, required=True)
    parser.add_argument("--early-holdout-manifest", type=Path)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", default=["pick_and_lift", "slide_cabinet_open",
                         "open_box", "close_box", "toilet_seat_up"])
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--per-task-original", type=int, default=512)
    parser.add_argument("--per-task-recovery", type=int, default=384)
    parser.add_argument("--per-task-selection", type=int, default=128)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-batch-size", type=int, default=128)
    parser.add_argument("--handoff-window-steps", type=int, default=12)
    parser.add_argument("--handoff-sampling-boost", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=20260913)
    args = parser.parse_args()
    if min(args.horizon, args.per_task_original, args.per_task_recovery,
           args.per_task_selection, args.steps, args.batch_size,
           args.train_batch_size, args.handoff_window_steps) < 1:
        raise ValueError("all count and horizon arguments must be positive")
    if args.handoff_sampling_boost < 1:
        raise ValueError("handoff sampling boost must be at least one")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = load_torch(args.adapter)
    model = make_model(checkpoint, build_backbone(load_torch(args.base_checkpoint)))
    grid = int(checkpoint["ei_config"].get("highres_query_grid_size", 0))
    dataset_args = dict(feature_cache_root=args.feature_cache_root,
                        spatial_cache_root=args.spatial_cache_root,
                        spatial_grid_size=16,
                        highres_spatial_cache_root=args.highres_spatial_cache_root,
                        highres_query_grid_size=grid)
    train = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=args.tasks, **dataset_args)
    selection = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=args.tasks, **dataset_args)
    late = RLBenchEIWAMDataset.from_manifest(
        args.late_holdout_manifest, split="train", tasks=["pick_and_lift"],
        **dataset_args)
    early = (RLBenchEIWAMDataset.from_manifest(
        args.early_holdout_manifest, split="train", tasks=["pick_and_lift"],
        **dataset_args) if args.early_holdout_manifest else None)
    heldout_origins = {4, 5, 6, 7, 12, 13, 14, 15}
    original_ids = chosen_indices(train, source="original",
                                  per_task=args.per_task_original,
                                  horizon=args.horizon,
                                  heldout_pick_origins=heldout_origins,
                                  handoff_window_steps=args.handoff_window_steps)
    recovery_ids = chosen_indices(train, source="recovery",
                                  per_task=args.per_task_recovery,
                                  horizon=args.horizon,
                                  heldout_pick_origins=heldout_origins,
                                  handoff_window_steps=args.handoff_window_steps)
    selection_ids = chosen_indices(selection, source="original",
                                   per_task=args.per_task_selection,
                                   horizon=args.horizon,
                                   heldout_pick_origins=set(),
                                   handoff_window_steps=args.handoff_window_steps)
    late_ids = [index for index, window in enumerate(late.windows)
                if late.episodes[window.episode_index].min_training_timestep > 0
                and 4 <= (late.episodes[window.episode_index].episode_index - 3000) // 16 <= 7
                and window.timestep + args.horizon < late.episodes[window.episode_index].frames]
    late_handoff_ids = handoff_indices(late, origins={4, 5, 6, 7},
                                       horizon=args.horizon,
                                       handoff_window_steps=args.handoff_window_steps)
    early_handoff_ids = (handoff_indices(early, origins={12, 13, 14, 15},
                                        horizon=args.horizon,
                                        handoff_window_steps=args.handoff_window_steps)
                         if early is not None else [])
    train_handoff_positions = [i for i, index in enumerate(recovery_ids)
                               if train.windows[index].timestep - train.episodes[
                                   train.windows[index].episode_index].min_training_timestep
                               < args.handoff_window_steps]
    print(json.dumps({"selected_windows": {
        "original": len(original_ids), "recovery": len(recovery_ids),
        "recovery_handoff": len(train_handoff_positions),
        "selection": len(selection_ids), "late_holdout": len(late_ids),
        "late_handoff": len(late_handoff_ids),
        "early_handoff": len(early_handoff_ids)}}), flush=True)
    encoded_original = encode(train, original_ids, model, args.horizon, args.batch_size)
    encoded_recovery = encode(train, recovery_ids, model, args.horizon, args.batch_size)
    encoded_selection = encode(selection, selection_ids, model, args.horizon, args.batch_size)
    encoded_late = encode(late, late_ids, model, args.horizon, args.batch_size)
    encoded_late_handoff = encode(late, late_handoff_ids, model, args.horizon, args.batch_size)
    encoded_early_handoff = (encode(early, early_handoff_ids, model, args.horizon,
                                    args.batch_size) if early is not None and early_handoff_ids
                             else None)
    del model
    torch.cuda.empty_cache()
    features = torch.cat((encoded_original[0], encoded_recovery[0])).cuda()
    targets = torch.cat((encoded_original[1], encoded_recovery[1])).cuda() / 0.1
    names = encoded_original[3] + encoded_recovery[3]
    groups = [f"{name}/{source}" for source, encoded in
              (("original", encoded_original), ("recovery", encoded_recovery))
              for name in encoded[3]]
    counts = {group: groups.count(group) for group in set(groups)}
    weights = torch.tensor([1.0 / counts[group] for group in groups], device="cuda")
    if train_handoff_positions:
        handoff_rows = torch.as_tensor(
            [len(original_ids) + i for i in train_handoff_positions], device="cuda")
        weights[handoff_rows] *= args.handoff_sampling_boost
    probe = nn.Sequential(nn.LayerNorm(features.shape[1]),
                          nn.Linear(features.shape[1], 128), nn.SiLU(),
                          nn.Linear(128, 3)).cuda()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=3e-4, weight_decay=1e-4)
    best_score = float("inf")
    best_step = 0
    history = []
    args.out.mkdir(parents=True, exist_ok=True)
    for step in range(1, args.steps + 1):
        probe.train()
        choice = torch.multinomial(weights, args.train_batch_size, replacement=True)
        loss = F.smooth_l1_loss(probe(features[choice]), targets[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            probe.eval()
            metrics = evaluate(probe, encoded_selection)
            score = float(np.mean([row["waypoint_l2_mean_mm"] for row in metrics.values()]))
            history.append({"step": step, "train_loss": float(loss),
                            "selection_macro_l2_mm": score})
            if score < best_score:
                best_score, best_step = score, step
                torch.save({"schema": "sparseroute-wam.rlbench-local-waypoint-probe.v1",
                            "state_dict": {k: v.detach().cpu() for k, v in probe.state_dict().items()},
                            "horizon": args.horizon, "tasks": args.tasks,
                            "training_manifest": str(args.manifest),
                            "heldout_pick_origins": sorted(heldout_origins),
                            "handoff_window_steps": args.handoff_window_steps,
                            "handoff_sampling_boost": args.handoff_sampling_boost,
                            "selection_step": step}, args.out / "local_waypoint_probe_best.pt")
            print(json.dumps(history[-1]), flush=True)
    saved = load_torch(args.out / "local_waypoint_probe_best.pt")
    probe.load_state_dict(saved["state_dict"])
    probe.eval()
    report = {
        "schema": "sparseroute-wam.rlbench-local-waypoint-probe-audit.v1",
        "best_step": best_step,
        "trainable_parameters": sum(p.numel() for p in probe.parameters()),
        "frozen_body": True,
        "horizon": args.horizon,
        "heldout_pick_origins": sorted(heldout_origins),
        "handoff_window_steps": args.handoff_window_steps,
        "handoff_sampling_boost": args.handoff_sampling_boost,
        "recovery_handoff_train_windows": len(train_handoff_positions),
        "selection": evaluate(probe, encoded_selection),
        "late_onpolicy_trajectory_holdout": evaluate(probe, encoded_late),
        "late_onpolicy_handoff_holdout": evaluate(probe, encoded_late_handoff),
        "early_onpolicy_handoff_holdout": (evaluate(probe, encoded_early_handoff)
                                            if encoded_early_handoff is not None else None),
        "history": history,
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
