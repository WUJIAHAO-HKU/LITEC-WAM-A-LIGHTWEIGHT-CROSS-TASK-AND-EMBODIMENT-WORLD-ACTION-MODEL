#!/usr/bin/env python3
"""Measure train-only per-route phase lag for automatic reliability gating."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from sparseroute_wam.models.rlbench_keypose_route import RLBenchObservationProgress


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--point-cache-root", type=Path, required=True)
    parser.add_argument("--task", default="slide_cabinet_open")
    parser.add_argument("--episode-end", type=int, default=64)
    parser.add_argument("--slack-frames", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    if checkpoint.get("schema") != "sparseroute-wam.rlbench-point-route.v4":
        raise ValueError("expected a PointRoute-v4 checkpoint")
    tasks = [str(task) for task in checkpoint["tasks"]]
    task_index = tasks.index(args.task)
    config = checkpoint["progress_estimator_config"]
    model = RLBenchObservationProgress(
        state_dim=8, tasks=len(tasks), rank=int(config["rank"]),
        point_width=int(config["point_width"]), queries=int(config["queries"]),
    )
    model.load_state_dict(checkpoint["progress_estimator"], strict=True)
    model.eval()
    rows = []
    paths = sorted(
        args.data_root.glob(f"{args.task}/variation*/episode*.npz"),
        key=lambda path: int(path.stem[len("episode"):]),
    )
    for path in paths:
        episode_index = int(path.stem[len("episode"):])
        if episode_index >= args.episode_end:
            continue
        relative = path.relative_to(args.data_root)
        points = np.load(
            args.point_cache_root / relative.with_suffix(".points.npy"),
            mmap_mode="r",
        )
        states = np.load(
            args.point_cache_root / relative.with_suffix(".states.npy"),
            mmap_mode="r",
        )
        predictions = []
        for start in range(0, len(states), 256):
            stop = min(start + 256, len(states))
            point_batch = torch.from_numpy(
                np.asarray(points[start:stop], dtype=np.float32)
            )
            state_batch = torch.from_numpy(
                np.asarray(states[start:stop, :8], dtype=np.float32)
            )
            task_batch = torch.full((stop - start,), task_index, dtype=torch.long)
            predictions.append(torch.sigmoid(model(
                point_batch, state_batch, task_batch
            )).cpu().numpy())
        predicted = np.concatenate(predictions).astype(np.float32)
        expected = np.arange(len(states), dtype=np.float32) / max(len(states) - 1, 1)
        predicted_frame = predicted * max(len(states) - 1, 1)
        lag_frames = np.arange(len(states), dtype=np.float32) - predicted_frame
        rewind_pressure = np.maximum(lag_frames - float(args.slack_frames), 0.0)
        gripper = np.asarray(states[:, 7], dtype=np.float32)
        closed_seen = np.maximum.accumulate((gripper < 0.5).astype(np.int8)).astype(bool)
        postrelease = closed_seen & (gripper >= 0.5)
        rows.append({
            "episode_index": episode_index,
            "variation": path.parent.name,
            "frames": int(len(states)),
            "mae": float(np.mean(np.abs(predicted - expected))),
            "bias": float(np.mean(predicted - expected)),
            "max_lag_frames": float(np.max(lag_frames)),
            "p95_lag_frames": float(np.quantile(lag_frames, 0.95)),
            "rewind_pressure_frames": float(np.sum(rewind_pressure)),
            "rewind_pressure_rate": float(np.mean(rewind_pressure > 0.0)),
            "postrelease_max_lag_frames": (
                float(np.max(lag_frames[postrelease])) if np.any(postrelease) else None
            ),
            "terminal_prediction": float(predicted[-1]),
        })
    payload = {
        "schema": "sparseroute-wam.rlbench-trainonly-route-progress-reliability.v1",
        "task": args.task,
        "episode_range": [0, args.episode_end - 1],
        "slack_frames": args.slack_frames,
        "validation_data_used": False,
        "test_data_used": False,
        "routes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, args.output)
    for row in sorted(rows, key=lambda row: row["rewind_pressure_frames"], reverse=True):
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
