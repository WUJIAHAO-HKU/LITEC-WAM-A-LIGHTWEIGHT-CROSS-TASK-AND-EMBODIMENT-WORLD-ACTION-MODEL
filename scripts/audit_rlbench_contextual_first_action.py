#!/usr/bin/env python3
"""Compare learned first actions with train-only contextual expert targets."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from audit_rlbench_gripper_heads import make_model
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_arx5 import build_backbone, load_torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--feature-cache-root", required=True)
    parser.add_argument("--spatial-cache-root", required=True)
    parser.add_argument("--highres-spatial-cache-root", default=None)
    parser.add_argument("--highres-query-grid-size", type=int, default=0)
    parser.add_argument("--adapter", action="append", required=True)
    parser.add_argument("--task", default="reach_target")
    parser.add_argument("--task-action-scale", type=float, default=1.0)
    parser.add_argument("--origin-min-index", type=int, default=0)
    parser.add_argument("--origin-max-index", type=int, default=63)
    parser.add_argument("--handoff-window-steps", type=int, default=1)
    parser.add_argument("--prefix-steps", type=int, default=None)
    parser.add_argument("--first-close-window-start", type=int, default=None)
    parser.add_argument("--first-close-window-end", type=int, default=None)
    args = parser.parse_args()
    if not 0 <= args.origin_min_index <= args.origin_max_index <= 63:
        raise ValueError("contextual origin range must remain inside train 0..63")
    if args.handoff_window_steps < 1:
        raise ValueError("handoff window must be positive")
    if (args.first_close_window_start is None) != (args.first_close_window_end is None):
        raise ValueError("provide both first-close window bounds")
    if (args.first_close_window_start is not None
            and args.first_close_window_start > args.first_close_window_end):
        raise ValueError("first-close window start must not exceed end")
    torch.set_num_threads(4)
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=[args.task],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=args.highres_query_grid_size,
    )
    first_close_timestep = {}
    if args.first_close_window_start is not None:
        for position, episode in enumerate(data.episodes):
            if episode.task != args.task or episode.min_training_timestep <= 0:
                continue
            gripper = np.load(episode.path / "actions.npy", mmap_mode="r")[:, 6]
            closed = np.flatnonzero(gripper[episode.min_training_timestep:] < 0.5)
            if closed.size:
                first_close_timestep[position] = (
                    episode.min_training_timestep + int(closed[0])
                )
    indices = [
        index for index, window in enumerate(data.windows)
        if (
            data.episodes[window.episode_index].min_training_timestep > 0
            and (args.prefix_steps is None or
                 data.episodes[window.episode_index].min_training_timestep == args.prefix_steps)
            and args.origin_min_index <= (
                data.episodes[window.episode_index].episode_index - 3000
            ) // 16 <= args.origin_max_index
            and (
                args.first_close_window_start
                <= window.timestep - first_close_timestep[window.episode_index]
                <= args.first_close_window_end
                if args.first_close_window_start is not None
                and window.episode_index in first_close_timestep
                else args.first_close_window_start is None
                and 0 <= (
                    window.timestep - data.episodes[
                        window.episode_index].min_training_timestep
                ) < args.handoff_window_steps
            )
        )
    ]
    if not indices:
        raise RuntimeError("no contextual first-action windows")
    origins = np.asarray([
        (data.episodes[data.windows[index].episode_index].episode_index - 3000) // 16
        for index in indices
    ], dtype=np.int64)
    batch = {}
    samples = [data[index] for index in indices]
    for key, value in samples[0].items():
        if isinstance(value, torch.Tensor):
            batch[key] = torch.stack([sample[key] for sample in samples]).cuda()
    target = data.normalizer.denormalize_actions(
        batch["future_actions"][:, 0].cpu().numpy()
    )
    backbone = build_backbone(load_torch(args.base_checkpoint))
    results = {}
    for path in args.adapter:
        checkpoint = load_torch(path)
        model = make_model(checkpoint, backbone)
        with torch.no_grad():
            prediction = model.sample_rlbench_actions(
                batch, anchor_weight=1.0,
                task_action_scale=args.task_action_scale,
            )[:, 0].cpu().numpy()
        prediction = data.normalizer.denormalize_actions(prediction)
        error = prediction[:, :3] - target[:, :3]
        orientation_error = np.linalg.norm(prediction[:, 3:6] - target[:, 3:6], axis=1)
        # RLBench uses gripper=1 for open and 0 for closed; the policy emits
        # an open logit before the runtime applies its sigmoid threshold.
        expert_closed = target[:, 6] < 0.5
        predicted_closed = prediction[:, 6] < 0.0
        results[path] = {
            "n": len(indices),
            "position_error_mean_mm": float(np.linalg.norm(error, axis=1).mean() * 1000),
            "position_error_median_mm": float(np.median(np.linalg.norm(error, axis=1)) * 1000),
            "position_error_p90_mm": float(
                np.quantile(np.linalg.norm(error, axis=1), 0.9) * 1000
            ),
            "per_origin_position_error_mean_mm": {
                str(int(origin)): float(
                    np.linalg.norm(error[origins == origin], axis=1).mean() * 1000
                )
                for origin in np.unique(origins)
            },
            "orientation_vector_error_mean_rad": float(orientation_error.mean()),
            "orientation_vector_error_median_rad": float(np.median(orientation_error)),
            "expert_closed_count": int(expert_closed.sum()),
            "predicted_closed_count": int(predicted_closed.sum()),
            "gripper_class_accuracy": float(np.mean(predicted_closed == expert_closed)),
            "predicted_closed_probability_mean": float(
                (1.0 / (1.0 + np.exp(np.clip(prediction[:, 6], -30.0, 30.0)))).mean()
            ),
            "gripper_closed_recall": (
                float(np.mean(predicted_closed[expert_closed]))
                if expert_closed.any() else None
            ),
            "z_prediction_minus_expert_mean_mm": float(error[:, 2].mean() * 1000),
            "predicted_z_mean_mm": float(prediction[:, 2].mean() * 1000),
            "expert_z_mean_mm": float(target[:, 2].mean() * 1000),
        }
        del model
        torch.cuda.empty_cache()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
