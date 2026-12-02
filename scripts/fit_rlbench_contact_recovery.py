#!/usr/bin/env python3
"""Fit a compact train-only local contact recovery memory for RLBench EI-WAM."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_TASKS = (
    "close_box",
    "close_microwave",
    "toilet_seat_down",
    "slide_cabinet_open",
    "close_fridge",
    "open_box",
    "open_microwave",
    "toilet_seat_up",
    "open_fridge",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fit_task(
    episodes: list[dict],
    converted_root: Path,
    bins_per_episode: int,
    lookahead: int,
    min_motion_m: float,
) -> dict:
    positions: list[list[float]] = []
    deltas: list[list[float]] = []
    grippers: list[float] = []
    quaternions: list[list[float]] = []
    target_positions: list[list[float]] = []
    target_quaternions: list[list[float]] = []
    target_grippers: list[float] = []
    progress_values: list[float] = []
    target_progress_values: list[float] = []
    episode_count = 0
    for episode in sorted(episodes, key=lambda item: int(item["episode_index"])):
        if episode.get("split") != "train":
            continue
        path = converted_root / episode["relative_path"]
        ee_pose = np.load(path / "ee_pose.npy", mmap_mode="r")
        qpos = np.load(path / "qpos.npy", mmap_mode="r")
        length = min(len(ee_pose), len(qpos))
        if length < 2:
            continue
        episode_count += 1
        indices = np.unique(
            np.linspace(0, max(0, length - 2), bins_per_episode).round().astype(int)
        )
        for index in indices:
            future = min(int(index) + lookahead, length - 1)
            delta = np.asarray(ee_pose[future, :3] - ee_pose[index, :3], dtype=np.float32)
            norm = float(np.linalg.norm(delta))
            if norm < min_motion_m:
                continue
            positions.append(np.asarray(ee_pose[index, :3], dtype=np.float32).tolist())
            deltas.append(delta.tolist())
            grippers.append(float(qpos[index, -1] >= 0.5))
            current_quat = np.array(ee_pose[index, 3:7], dtype=np.float32, copy=True)
            current_quat /= max(float(np.linalg.norm(current_quat)), 1e-8)
            future_quat = np.array(ee_pose[future, 3:7], dtype=np.float32, copy=True)
            future_quat /= max(float(np.linalg.norm(future_quat)), 1e-8)
            quaternions.append(current_quat.tolist())
            target_positions.append(np.asarray(ee_pose[future, :3], dtype=np.float32).tolist())
            target_quaternions.append(future_quat.tolist())
            target_grippers.append(float(qpos[future, -1] >= 0.5))
            progress_values.append(float(index / max(length - 1, 1)))
            target_progress_values.append(float(future / max(length - 1, 1)))
    if not positions:
        raise RuntimeError("no moving train prototypes were fitted")
    array = np.asarray(deltas, dtype=np.float32)
    return {
        "train_episode_count": episode_count,
        "prototype_count": len(positions),
        "ee_xyz": positions,
        "delta_xyz": deltas,
        "gripper": grippers,
        "ee_quat": quaternions,
        "target_xyz": target_positions,
        "target_quat": target_quaternions,
        "target_gripper": target_grippers,
        "progress": progress_values,
        "target_progress": target_progress_values,
        "delta_norm_m": {
            "median": float(np.median(np.linalg.norm(array, axis=1))),
            "p95": float(np.quantile(np.linalg.norm(array, axis=1), 0.95)),
            "max": float(np.max(np.linalg.norm(array, axis=1))),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=list(DEFAULT_TASKS))
    parser.add_argument("--bins-per-episode", type=int, default=32)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--min-motion-m", type=float, default=5e-4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("expected a formal EI-WAM RLBench manifest")
    if not manifest.get("collection_complete"):
        raise ValueError("contact recovery requires the complete formal train collection")
    all_tasks = set(manifest["tasks"])
    unknown = set(args.tasks) - all_tasks
    if unknown:
        raise ValueError(f"tasks are absent from manifest: {sorted(unknown)}")
    converted_root = Path(manifest["converted_root"])
    grouped = {task: [] for task in args.tasks}
    for episode in manifest["episodes"]:
        if episode["task"] in grouped:
            grouped[episode["task"]].append(episode)
    task_routes = {
        task: fit_task(
            grouped[task],
            converted_root,
            args.bins_per_episode,
            args.lookahead,
            args.min_motion_m,
        )
        for task in args.tasks
    }
    prototype_count = sum(route["prototype_count"] for route in task_routes.values())
    artifact = {
        "schema": "sparseroute-wam.rlbench-contact-recovery.v3",
        "protocol": manifest["protocol"],
        "source_split": "train",
        "test_data_used": False,
        "validation_data_used": False,
        "formal_manifest": str(args.manifest.resolve()),
        "formal_manifest_sha256": sha256(args.manifest),
        "fit_config": {
            "bins_per_episode": args.bins_per_episode,
            "lookahead_frames": args.lookahead,
            "min_motion_m": args.min_motion_m,
        },
        "prototype_count": prototype_count,
        "estimated_float_payload_bytes": prototype_count * 21 * 4,
        "tasks": task_routes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2))
    print(
        f"[contact-recovery] wrote {args.output} with "
        f"{len(task_routes)} tasks and {prototype_count} train-only prototypes"
    )


if __name__ == "__main__":
    main()
