#!/usr/bin/env python3
"""Audit Table30-v2 ARX5 episodes and build a leakage-free EI-WAM manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sparseroute_wam.data.robochallenge_arx5 import (
    ARX5_TASKS,
    action_vector,
    state_vector,
)


def deterministic_split(task: str, episode: str, seed: int) -> str:
    value = hashlib.sha256(f"{seed}:{task}:{episode}".encode()).digest()
    bucket = int.from_bytes(value[:8], "big") % 1000
    if bucket < 800:
        return "train"
    if bucket < 900:
        return "val"
    return "test"


class RunningStats:
    def __init__(self, dimensions: int) -> None:
        self.count = 0
        self.sum = np.zeros(dimensions, dtype=np.float64)
        self.square_sum = np.zeros(dimensions, dtype=np.float64)

    def update(self, value: np.ndarray) -> None:
        value = np.asarray(value, dtype=np.float64)
        self.count += value.shape[0]
        self.sum += value.sum(axis=0)
        self.square_sum += np.square(value).sum(axis=0)

    def finalize(self, minimum_std: float = 1e-4) -> tuple[list[float], list[float]]:
        if self.count < 2:
            raise ValueError("not enough samples for statistics")
        mean = self.sum / self.count
        variance = np.maximum(self.square_sum / self.count - np.square(mean), 0.0)
        std = np.maximum(np.sqrt(variance), minimum_std)
        return mean.tolist(), std.tolist()


class RunningLinearCalibration:
    """Fit recorded velocity = scale * online finite difference + bias."""

    def __init__(self, dimensions: int) -> None:
        self.count = 0
        self.sum_x = np.zeros(dimensions, dtype=np.float64)
        self.sum_y = np.zeros(dimensions, dtype=np.float64)
        self.sum_x2 = np.zeros(dimensions, dtype=np.float64)
        self.sum_xy = np.zeros(dimensions, dtype=np.float64)

    def update(self, derived: np.ndarray, recorded: np.ndarray) -> None:
        derived = np.asarray(derived, dtype=np.float64)
        recorded = np.asarray(recorded, dtype=np.float64)
        if derived.shape != recorded.shape or derived.ndim != 2:
            raise ValueError("velocity calibration arrays must be matching matrices")
        self.count += derived.shape[0]
        self.sum_x += derived.sum(axis=0)
        self.sum_y += recorded.sum(axis=0)
        self.sum_x2 += np.square(derived).sum(axis=0)
        self.sum_xy += (derived * recorded).sum(axis=0)

    def finalize(self) -> tuple[list[float], list[float]]:
        if self.count < 2:
            raise ValueError("not enough velocity pairs for calibration")
        mean_x = self.sum_x / self.count
        mean_y = self.sum_y / self.count
        variance_x = self.sum_x2 / self.count - np.square(mean_x)
        covariance = self.sum_xy / self.count - mean_x * mean_y
        scale = covariance / np.maximum(variance_x, 1e-12)
        bias = mean_y - scale * mean_x
        return scale.tolist(), bias.tolist()


def read_states(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = []
    actions = []
    timestamps = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            states.append(state_vector(row))
            actions.append(action_vector(row))
            timestamps.append(float(row["timestamp"]))
    return np.stack(states), np.stack(actions), np.asarray(timestamps, dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--context-frames", type=int, default=5)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument("--tasks", nargs="*", default=list(ARX5_TASKS))
    parser.add_argument(
        "--visual-cache-root",
        type=Path,
        default=None,
        help=(
            "Allow episodes whose source videos were intentionally discarded after "
            "an atomic frozen-feature cache was created. Cache shape, view count, "
            "hidden width and dtype are validated against episode metadata."
        ),
    )
    parser.add_argument(
        "--normalization-source",
        type=Path,
        default=None,
        help=(
            "Reuse normalization and online velocity calibration from an existing "
            "manifest. This keeps previously trained routed adapters numerically "
            "compatible when new tasks are appended."
        ),
    )
    args = parser.parse_args()

    root = args.dataset_root.resolve()
    visual_cache_root = (
        args.visual_cache_root.resolve() if args.visual_cache_root is not None else None
    )
    visual_cache_hidden = None
    if visual_cache_root is not None:
        cache_metadata = json.loads(
            (visual_cache_root / "cache_meta.json").read_text(encoding="utf-8")
        )
        if cache_metadata.get("schema") != "sparseroute-wam.arx5-frozen-visual-cache.v1":
            raise ValueError("visual cache has an incompatible schema")
        if int(cache_metadata.get("frame_interval", -1)) != args.frame_interval:
            raise ValueError("visual cache frame interval does not match manifest")
        if cache_metadata.get("view_order") != ["cam_global", "cam_arm", "cam_side"]:
            raise ValueError("visual cache view order does not match ARX5 contract")
        if cache_metadata.get("dtype") != "float16":
            raise ValueError("visual cache must use float16")
        visual_cache_hidden = int(cache_metadata["hidden"])
    episodes = []
    action_stats = RunningStats(7)
    state_stats = RunningStats(14)
    velocity_calibration = RunningLinearCalibration(7)
    split_counts: dict[str, Counter] = defaultdict(Counter)
    robot_counts: dict[str, Counter] = defaultdict(Counter)
    prompts: dict[str, str] = {}

    for task in args.tasks:
        task_root = root / "raw" / task / task
        task_info = json.loads((task_root / "meta" / "task_info.json").read_text())
        prompts[task] = task_info["task_desc"]["prompt"]
        for episode_path in sorted((task_root / "data").glob("episode_*")):
            metadata = json.loads(
                (episode_path / "meta" / "episode_meta.json").read_text()
            )
            frames = int(metadata["frames"])
            states_path = episode_path / "states" / "states.jsonl"
            states, actions, timestamps = read_states(states_path)
            if states.shape != (frames, 14) or actions.shape != (frames, 7):
                raise ValueError(
                    f"frame mismatch {episode_path}: meta={frames}, "
                    f"states={states.shape}, actions={actions.shape}"
                )
            videos_complete = True
            for camera in ("cam_global", "cam_side", "cam_arm"):
                video = episode_path / "videos" / f"{camera}_rgb.mp4"
                if not video.is_file() or video.stat().st_size == 0:
                    videos_complete = False
            visual_source = "source_videos"
            if not videos_complete:
                if visual_cache_root is None:
                    raise FileNotFoundError(episode_path / "videos")
                cache_path = visual_cache_root / task / f"{episode_path.name}.npy"
                if not cache_path.is_file():
                    raise FileNotFoundError(cache_path)
                cached = np.load(cache_path, mmap_mode="r")
                expected_cached_frames = (
                    frames + args.frame_interval - 1
                ) // args.frame_interval
                expected_shape = (expected_cached_frames, 3, visual_cache_hidden)
                if cached.shape != expected_shape or cached.dtype != np.float16:
                    raise ValueError(
                        f"invalid frozen visual cache {cache_path}: "
                        f"{cached.shape}/{cached.dtype} != {expected_shape}/float16"
                    )
                visual_source = "verified_frozen_visual_cache"
            split = deterministic_split(task, episode_path.name, args.seed)
            if split == "train":
                state_stats.update(states[:: args.frame_interval])
                action_stats.update(actions[:: args.frame_interval])
                interval = args.frame_interval
                delta_time = timestamps[interval:] - timestamps[:-interval]
                valid = (delta_time > 1e-3) & (delta_time < 1.0)
                derived_velocity = (
                    actions[interval:][valid] - actions[:-interval][valid]
                ) / delta_time[valid, None]
                recorded_velocity = np.concatenate(
                    (states[interval:, 6:12], states[interval:, 13:14]), axis=1
                )[valid]
                velocity_calibration.update(derived_velocity, recorded_velocity)
            robot_id = str(metadata["robot_id"])
            split_counts[task][split] += 1
            robot_counts[task][robot_id] += 1
            episode_record = {
                "task": task,
                "episode_name": episode_path.name,
                "relative_path": str(episode_path.relative_to(root)),
                "split": split,
                "frames": frames,
                "robot_id": robot_id,
            }
            if visual_source != "source_videos":
                episode_record["visual_source"] = visual_source
            episodes.append(episode_record)

    for task in args.tasks:
        if any(split_counts[task][split] == 0 for split in ("train", "val", "test")):
            raise ValueError(f"task lacks a split: {task} {dict(split_counts[task])}")
    action_mean, action_std = action_stats.finalize()
    state_mean, state_std = state_stats.finalize()
    velocity_scale, velocity_bias = velocity_calibration.finalize()
    normalization = {
        "fit_split": "train_only",
        "train": {
            "action_mean": action_mean,
            "action_std": action_std,
            "state_mean": state_mean,
            "state_std": state_std,
        },
    }
    online_state_calibration = {
        "fit_split": "train_only",
        "input": "timestamped_finite_difference_of_joint_and_gripper_position",
        "target": "recorded_joint_and_gripper_velocity",
        "frame_interval": args.frame_interval,
        "scale": velocity_scale,
        "bias": velocity_bias,
        "samples": velocity_calibration.count,
    }
    normalization_source = None
    if args.normalization_source is not None:
        source_path = args.normalization_source.resolve()
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source.get("schema") != "sparseroute-wam.robochallenge-arx5-manifest.v1":
            raise ValueError("normalization source has an incompatible schema")
        source_temporal = source.get("temporal_contract", {})
        for field, expected in (
            ("context_frames", args.context_frames),
            ("horizon", args.horizon),
            ("frame_interval", args.frame_interval),
            ("window_stride", args.window_stride),
        ):
            if int(source_temporal.get(field, -1)) != int(expected):
                raise ValueError(
                    f"normalization source temporal mismatch for {field}: "
                    f"{source_temporal.get(field)} != {expected}"
                )
        normalization = source["normalization"]
        online_state_calibration = source["online_state_calibration"]
        normalization_source = str(source_path)
    payload = {
        "schema": "sparseroute-wam.robochallenge-arx5-manifest.v1",
        "dataset_root": str(root),
        "tasks": list(args.tasks),
        "task_prompts": prompts,
        "split_contract": {
            "unit": "episode",
            "method": "sha256(task,episode,seed)",
            "seed": args.seed,
            "ratios": {"train": 0.8, "val": 0.1, "test": 0.1},
        },
        "temporal_contract": {
            "source_fps": 30,
            "context_frames": args.context_frames,
            "horizon": args.horizon,
            "frame_interval": args.frame_interval,
            "window_stride": args.window_stride,
            "control_duration_seconds": args.frame_interval / 30.0,
            "action_type": "leftjoint",
            "action_semantics": "absolute_target_6_joint_radians_plus_gripper_width_m",
        },
        "normalization": normalization,
        "online_state_calibration": online_state_calibration,
        "normalization_source": normalization_source,
        "counts": {
            task: dict(split_counts[task]) for task in args.tasks
        },
        "robot_ids": {
            task: dict(robot_counts[task]) for task in args.tasks
        },
        "episodes": episodes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "episodes": len(episodes),
                "counts": payload["counts"],
                "robot_ids": payload["robot_ids"],
                "train_samples_for_stats": action_stats.count,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
