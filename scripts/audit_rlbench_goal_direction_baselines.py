"""Task-mean terminal direction baseline for the frozen-context goal probe."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset


def normalized_delta(poses: np.ndarray, timestep: int) -> np.ndarray | None:
    delta = poses[-1, :3] - poses[timestep, :3]
    norm = float(np.linalg.norm(delta))
    return None if norm <= 0.03 else delta / norm


def directions(dataset: RLBenchEIWAMDataset):
    pose_cache = {
        index: np.load(episode.path / "ee_pose.npy")
        for index, episode in enumerate(dataset.episodes)
    }
    for window in dataset.windows:
        episode = dataset.episodes[window.episode_index]
        direction = normalized_delta(pose_cache[window.episode_index], window.timestep)
        if direction is not None:
            yield episode, window, direction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--full-manifest", type=Path, required=True)
    args = parser.parse_args()
    train = RLBenchEIWAMDataset.from_manifest(args.manifest, split="train")
    val = RLBenchEIWAMDataset.from_manifest(args.manifest, split="val")
    full = RLBenchEIWAMDataset.from_manifest(
        args.full_manifest, split="train",
        tasks=["reach_target", "close_box", "close_microwave"],
    )
    means = defaultdict(list)
    for episode, _, direction in directions(train):
        means[episode.task].append(direction)
    means = {
        task: np.mean(value, axis=0) / max(np.linalg.norm(np.mean(value, axis=0)), 1e-9)
        for task, value in means.items()
    }
    report = {}
    for split_name, dataset in (("offline_val", val), ("contextual_holdout", full)):
        scores = defaultdict(list)
        for episode, window, direction in directions(dataset):
            if split_name == "contextual_holdout" and not (
                episode.min_training_timestep > 0
                and 12 <= (episode.episode_index - 3000) // 16 <= 15
                and window.timestep == episode.min_training_timestep
            ):
                continue
            scores[episode.task].append(float(np.dot(means[episode.task], direction)))
        per_task = {task: float(np.mean(values)) for task, values in sorted(scores.items())}
        report[split_name] = {
            "task_macro_cosine": float(np.mean(list(per_task.values()))),
            "per_task_cosine": per_task,
            "per_task_counts": {task: len(values) for task, values in sorted(scores.items())},
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
