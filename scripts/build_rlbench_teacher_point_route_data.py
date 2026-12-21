#!/usr/bin/env python3
"""Build a split-safe point-route dataset from original demos and successful train rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_keypose_route import build_point_route_features


HELDOUT = {"pick_and_lift": 730007, "slide_cabinet_open": 730008}
VARIATION = {"pick_and_lift": 0, "slide_cabinet_open": 1}


def checked_link(source: Path, destination: Path) -> None:
    resolved = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(resolved)


def teacher_arrays(source: Path, frames: int, grid_size: int) -> tuple[np.ndarray, np.ndarray]:
    traces = sorted((source / "trace").glob("step_*.npz"))
    if len(traces) != frames:
        raise ValueError(f"teacher trace length mismatch: {source}")
    points, states = [], []
    for step, trace in enumerate(traces, 1):
        if trace.stem != f"step_{step:04d}":
            raise ValueError(f"teacher trace has a missing frame: {source}")
        with np.load(trace) as data:
            pose = np.asarray(data["ee_pose"], np.float32)
            qpos = np.asarray(data["qpos"], np.float32)
            if pose.shape != (7,) or qpos.shape != (8,):
                raise ValueError(f"teacher proprio shape mismatch: {trace}")
            feature = build_point_route_features(
                data["front_rgb"], data["wrist_rgb"],
                data["front_points"], data["wrist_points"],
                pose[:3], grid_size,
            )
        points.append(feature)
        states.append(np.concatenate((pose, qpos[7:8])))
    return np.stack(points), np.stack(states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--original-point-cache", type=Path, required=True)
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, default=None)
    parser.add_argument("--recovery-point-cache", type=Path, default=None)
    parser.add_argument("--additional-recovery-root", type=Path, action="append", default=[])
    parser.add_argument("--additional-recovery-point-cache", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--grid-size", type=int, default=16)
    args = parser.parse_args()
    if args.grid_size != 16:
        raise ValueError("original point cache was built at grid size 16")
    if (args.recovery_root is None) != (args.recovery_point_cache is None):
        raise ValueError("recovery images and metric point cache must be provided together")
    if len(args.additional_recovery_root) != len(args.additional_recovery_point_cache):
        raise ValueError("additional recovery roots and point caches must be paired")
    if args.additional_recovery_root and args.recovery_root is None:
        raise ValueError("a primary recovery root is required")
    output = args.output_root.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    teacher_by_task = {task: [] for task in HELDOUT}
    for meta_path in sorted(args.teacher_root.glob("*/metadata.json")):
        meta = json.loads(meta_path.read_text())
        task = meta.get("task")
        if task not in teacher_by_task:
            continue
        if (meta.get("schema") != "sparseroute-wam.rlbench-teacher-distillation-demo.v1"
                or meta.get("teacher_final_success") is not True
                or meta.get("split") != "train"
                or meta.get("official_validation_used")
                or meta.get("sealed_test_used")
                or meta.get("fixed_state_bank_used")):
            raise ValueError(f"teacher provenance failed: {meta_path}")
        seed = int(meta["origin_train_seed"])
        if not 730000 <= seed <= 730063:
            raise ValueError(f"teacher seed is outside training: {meta_path}")
        if seed != HELDOUT[task]:
            teacher_by_task[task].append((seed, meta, meta_path.parent))
    if any(len(rows) < 4 for rows in teacher_by_task.values()):
        raise ValueError("insufficient successful teacher train traces")
    recovery_by_task = {task: [] for task in HELDOUT}
    recovery_sources = (
        [(args.recovery_root, args.recovery_point_cache)]
        if args.recovery_root is not None else []
    ) + list(zip(args.additional_recovery_root,
                 args.additional_recovery_point_cache))
    for recovery_root, recovery_point_cache in recovery_sources:
        for meta_path in sorted(recovery_root.glob("*/metadata.json")):
            meta = json.loads(meta_path.read_text())
            task = meta.get("task")
            if task not in recovery_by_task:
                continue
            if (meta.get("schema") != "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1"
                    or meta.get("expert_final_success") is not True
                    or meta.get("split") != "train"
                    or meta.get("official_validation_used")
                    or meta.get("sealed_test_used")
                    or not 0 <= int(meta["origin_train_episode_index"]) <= 63):
                raise ValueError(f"recovery provenance failed: {meta_path}")
            cache = (recovery_point_cache / task /
                     f"variation{int(meta['variation'])}" / f"episode{int(meta['episode_index'])}")
            points = np.load(Path(f"{cache}.points.npy"), mmap_mode="r")
            states = np.load(Path(f"{cache}.states.npy"), mmap_mode="r")
            if (points.shape != (int(meta["frames"]), 512, 8)
                    or states.shape != (int(meta["frames"]), 8)
                    or not 0 < int(meta["min_training_timestep"]) < int(meta["frames"]) - 4):
                raise ValueError(f"recovery point cache is inconsistent: {meta_path}")
            recovery_by_task[task].append((meta, meta_path.parent, cache))
    val_start = 64 + max(len(teacher_by_task[task]) + len(recovery_by_task[task])
                         for task in HELDOUT)
    data_root = output / "data"
    point_root = output / "point_cache"
    mappings = []
    for task, variation in VARIATION.items():
        folder = Path(task) / f"variation{variation}"
        for source_index in range(72):
            destination_index = source_index if source_index < 64 else val_start + source_index - 64
            original = args.original_root / folder / f"episode{source_index}.npz"
            cache = args.original_point_cache / folder / f"episode{source_index}"
            target = data_root / folder / f"episode{destination_index}.npz"
            checked_link(original, target)
            for suffix in ("points.npy", "states.npy"):
                checked_link(Path(f"{cache}.{suffix}"),
                             point_root / folder / f"episode{destination_index}.{suffix}")
            mappings.append({"task": task, "new_index": destination_index,
                             "source_index": source_index,
                             "source_split": "train" if source_index < 64 else "offline_val",
                             "source": str(original.resolve())})
        for offset, (seed, meta, episode) in enumerate(sorted(teacher_by_task[task])):
            destination_index = 64 + offset
            target = data_root / folder / f"episode{destination_index}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            points, states = teacher_arrays(Path(meta["source_trace"]),
                                            int(meta["frames"]), args.grid_size)
            if points.shape != (int(meta["frames"]), 512, 8):
                raise ValueError(f"teacher point feature shape mismatch: {episode}")
            np.savez(target, source_train_seed=np.asarray(seed, np.int64))
            cache = point_root / folder / f"episode{destination_index}"
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(Path(f"{cache}.points.npy"), points)
            np.save(Path(f"{cache}.states.npy"), states)
            mappings.append({"task": task, "new_index": destination_index,
                             "source_index": int(meta["origin_train_episode_index"]),
                             "source_split": "train", "source": str(episode.resolve()),
                             "kind": "successful_trainonly_teacher_rollout"})
        for offset, (meta, episode, cache) in enumerate(recovery_by_task[task]):
            destination_index = 64 + len(teacher_by_task[task]) + offset
            target = data_root / folder / f"episode{destination_index}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target,
                     source_train_seed=np.asarray(int(meta["origin_train_seed"]), np.int64),
                     min_training_timestep=np.asarray(
                         int(meta["min_training_timestep"]), np.int64))
            for suffix in ("points.npy", "states.npy"):
                checked_link(Path(f"{cache}.{suffix}"),
                             point_root / folder / f"episode{destination_index}.{suffix}")
            mappings.append({"task": task, "new_index": destination_index,
                             "source_index": int(meta["origin_train_episode_index"]),
                             "source_split": "train", "source": str(episode.resolve()),
                             "min_training_timestep": int(meta["min_training_timestep"]),
                             "kind": "successful_trainonly_onpolicy_expert_recovery"})
    report = {
        "schema": ("sparseroute-wam.rlbench-point-route-teacher-recovery-trainonly.v2"
                   if args.recovery_root is not None else
                   "sparseroute-wam.rlbench-point-route-teacher-trainonly.v1"),
        "data_root": str(data_root), "point_cache_root": str(point_root),
        "train_episode_end": val_start, "total_episode_end": val_start + 8,
        "teacher_train_count": {task: len(rows) for task, rows in teacher_by_task.items()},
        "recovery_train_count": {task: len(rows) for task, rows in recovery_by_task.items()},
        "official_validation_used": False, "sealed_test_used": False,
        "mappings": mappings,
    }
    (output / "source.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in (
        "data_root", "point_cache_root", "train_episode_end", "total_episode_end",
        "teacher_train_count", "recovery_train_count",
        "official_validation_used", "sealed_test_used",
    )}))


if __name__ == "__main__":
    main()
