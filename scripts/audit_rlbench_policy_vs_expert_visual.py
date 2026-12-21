#!/usr/bin/env python3
"""Read-only train-demo visual proximity audit of a failed policy rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("task")
    parser.add_argument("video", type=Path)
    parser.add_argument("spatial_cache", type=Path)
    parser.add_argument("--demo-stride", type=int, default=4)
    parser.add_argument("--live-stride", type=int, default=4)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    root = Path(payload["converted_root"])
    train_features, train_grippers, train_episode_ids, train_timesteps = [], [], [], []
    for item in payload["episodes"]:
        if item["split"] != "train" or item["task"] != args.task:
            continue
        episode_id = int(item["episode_index"])
        cache = np.load(
            args.spatial_cache / args.task / f"variation_{int(item['variation'])}"
            / f"episode_{episode_id:03d}.npy", mmap_mode="r"
        )
        actions = np.load(root / item["relative_path"] / "actions.npy", mmap_mode="r")
        indices = np.arange(0, min(len(cache), len(actions)), args.demo_stride)
        front16 = cache[indices, 0].transpose(0, 2, 3, 1).astype(np.float32)
        front8 = front16.reshape(len(indices), 8, 2, 8, 2, 3).mean(axis=(2, 4))
        train_features.append(front8.reshape(len(indices), -1))
        train_grippers.append(actions[indices, 6] < 0.5)
        train_episode_ids.extend([episode_id] * len(indices))
        train_timesteps.extend(indices.tolist())
    train_features = np.concatenate(train_features).astype(np.float32)
    train_closed = np.concatenate(train_grippers)
    train_episode_ids = np.asarray(train_episode_ids)
    train_timesteps = np.asarray(train_timesteps)
    reader = imageio.get_reader(args.video)
    frames = []
    for index, frame in enumerate(reader):
        if index % args.live_stride == 0:
            rgb8 = Image.fromarray(np.asarray(frame, np.uint8)).resize(
                (8, 8), getattr(Image, "Resampling", Image).BILINEAR
            )
            frames.append((index, np.asarray(rgb8, np.float32).reshape(-1)))
    reader.close()
    live_indices = np.asarray([row[0] for row in frames])
    live = np.stack([row[1] for row in frames])
    distances = (
        np.sum(live * live, axis=1, keepdims=True)
        + np.sum(train_features * train_features, axis=1)[None, :]
        - 2.0 * live @ train_features.T
    ) / live.shape[1]
    np.maximum(distances, 0.0, out=distances)
    nearest = np.argmin(distances, axis=1)
    nearest_open = np.argmin(np.where(train_closed[None], np.inf, distances), axis=1)
    nearest_closed = np.argmin(np.where(train_closed[None], distances, np.inf), axis=1)
    chunks = []
    for start in range(0, len(live), 25):
        end = min(start + 25, len(live))
        select = slice(start, end)
        chunks.append({
            "video_step_range": [int(live_indices[start]), int(live_indices[end - 1])],
            "nearest_train_frame_rgb_rmse": float(np.sqrt(np.mean(distances[select, nearest[select]]))),
            "nearest_frame_closed_fraction": float(np.mean(train_closed[nearest[select]])),
            "closed_vs_open_nearest_rmse_gap": float(np.sqrt(np.mean(
                distances[select, nearest_closed[select]]
            )) - np.sqrt(np.mean(distances[select, nearest_open[select]]))),
            "nearest_episode_ids": sorted(set(map(int, train_episode_ids[nearest[select]]))),
            "nearest_train_timestep_median": float(np.median(train_timesteps[nearest[select]])),
        })
    print(json.dumps({
        "task": args.task, "live_frames_sampled": len(live),
        "train_frames_sampled": len(train_features),
        "overall_nearest_closed_fraction": float(np.mean(train_closed[nearest])),
        "chunks": chunks,
    }, indent=2))


if __name__ == "__main__":
    main()
