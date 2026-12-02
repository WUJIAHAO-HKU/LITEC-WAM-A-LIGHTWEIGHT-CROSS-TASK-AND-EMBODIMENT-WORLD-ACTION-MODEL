#!/usr/bin/env python3
"""Read-only nearest train-demo diagnostics for policy-visible trace frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def downsample_rgb(rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, np.uint8))
    image = image.resize((8, 8), getattr(Image, "Resampling", Image).BILINEAR)
    return np.asarray(image, np.float32).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("task")
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("spatial_cache", type=Path)
    parser.add_argument("--demo-stride", type=int, default=4)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    root = Path(payload["converted_root"])
    demos = []
    for item in payload["episodes"]:
        if item["split"] != "train" or item["task"] != args.task:
            continue
        episode_id = int(item["episode_index"])
        cache = np.load(
            args.spatial_cache / args.task / f"variation_{int(item['variation'])}"
            / f"episode_{episode_id:03d}.npy", mmap_mode="r"
        )
        path = root / item["relative_path"]
        poses = np.load(path / "ee_pose.npy", mmap_mode="r")
        actions = np.load(path / "actions.npy", mmap_mode="r")
        indices = np.arange(0, min(len(cache), len(poses), len(actions)), args.demo_stride)
        view16 = cache[indices].transpose(0, 1, 3, 4, 2).astype(np.float32)
        view8 = view16.reshape(len(indices), 2, 8, 2, 8, 2, 3).mean(axis=(3, 5))
        demos.append((view8.reshape(len(indices), -1), poses[indices, :3],
                      actions[indices, :3], actions[indices, 6]))
    demo_visual = np.concatenate([row[0] for row in demos])
    demo_xyz = np.concatenate([row[1] for row in demos])
    demo_action = np.concatenate([row[2] for row in demos])
    demo_gripper = np.concatenate([row[3] for row in demos])
    records = []
    for path in sorted(args.trace_dir.glob("step_*.npz")):
        with np.load(path) as value:
            wrist = value["wrist_rgb"]
            if wrist.size == 0:
                continue
            visual = np.concatenate((
                downsample_rgb(value["front_rgb"]), downsample_rgb(wrist)
            ))
            xyz = value["ee_pose"][:3].astype(np.float32)
            requested = value["requested_action"].astype(np.float32)
        visual_mse = np.mean((demo_visual - visual[None]) ** 2, axis=1)
        pose_distance = np.linalg.norm(demo_xyz - xyz[None], axis=1)
        cost = visual_mse / (20.0 ** 2) + (pose_distance / 0.15) ** 2
        nearest = int(np.argmin(cost))
        live_delta = requested[:3] - xyz
        nearest_delta = demo_action[nearest]
        cosine = float(np.dot(live_delta, nearest_delta) / (
            max(np.linalg.norm(live_delta) * np.linalg.norm(nearest_delta), 1e-9)
        ))
        records.append({
            "step": int(path.stem.split("_")[-1]),
            "live_gripper_closed": bool(requested[7] < 0.5),
            "nearest_demo_gripper_closed": bool(demo_gripper[nearest] < 0.5),
            "nearest_demo_visual_rmse": float(np.sqrt(visual_mse[nearest])),
            "nearest_demo_pose_distance_m": float(pose_distance[nearest]),
            "action_xyz_cosine": cosine,
            "action_xyz_mae_m": float(np.mean(np.abs(live_delta - nearest_delta))),
            "requested_action_xyz_norm_m": float(np.linalg.norm(live_delta)),
            "nearest_demo_action_xyz_norm_m": float(np.linalg.norm(nearest_delta)),
        })
    if not records:
        raise RuntimeError("no complete policy-visible trace frames")
    result = {
        "task": args.task,
        "trace_frames": len(records),
        "step_range": [records[0]["step"], records[-1]["step"]],
        "live_gripper_closed_fraction": float(np.mean([
            row["live_gripper_closed"] for row in records
        ])),
        "nearest_demo_gripper_closed_fraction": float(np.mean([
            row["nearest_demo_gripper_closed"] for row in records
        ])),
        "nearest_demo_visual_rmse_mean": float(np.mean([
            row["nearest_demo_visual_rmse"] for row in records
        ])),
        "nearest_demo_pose_distance_m_mean": float(np.mean([
            row["nearest_demo_pose_distance_m"] for row in records
        ])),
        "action_xyz_cosine_mean": float(np.mean([
            row["action_xyz_cosine"] for row in records
        ])),
        "action_xyz_mae_m_mean": float(np.mean([
            row["action_xyz_mae_m"] for row in records
        ])),
        "first_five": records[:5],
        "last_five": records[-5:],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
