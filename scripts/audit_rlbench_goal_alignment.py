"""Check whether an expert episode's terminal EE pose is a useful direction target.

This is a train-split diagnostic, not an inference-time expert/trajectory route.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    root = Path(payload["converted_root"])
    grouped: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for row in payload["episodes"]:
        if row["split"] != "train" or row["task"] not in args.tasks:
            continue
        source = (
            "contextual_recovery" if int(row["episode_index"]) >= 3000
            else "start_perturb" if int(row["episode_index"]) >= 1000
            else "original"
        )
        path = Path(row.get("absolute_path", root / row["relative_path"]))
        poses = np.load(path / "ee_pose.npy", mmap_mode="r")
        actions = np.load(path / "actions.npy", mmap_mode="r")
        start = int(row.get("min_training_timestep", 0))
        if poses.shape[0] != actions.shape[0] or start >= len(poses) - 1:
            raise ValueError(f"invalid episode shape or handoff: {path}")
        goal = np.asarray(poses[-1, :3] - poses[start, :3], dtype=np.float64)
        action = np.asarray(actions[start, :3], dtype=np.float64)
        distance = float(np.linalg.norm(goal))
        step = float(np.linalg.norm(action))
        cosine = float(np.dot(goal, action) / max(distance * step, 1e-12))
        grouped[(row["task"], source)].append((cosine, distance, step))
    report = {}
    for (task, source), rows in sorted(grouped.items()):
        value = np.asarray(rows)
        report[f"{task}/{source}"] = {
            "episodes": len(rows),
            "first_action_goal_cosine_mean": float(value[:, 0].mean()),
            "first_action_goal_cosine_median": float(np.median(value[:, 0])),
            "first_action_points_toward_goal_fraction": float((value[:, 0] > 0).mean()),
            "terminal_goal_distance_mean_m": float(value[:, 1].mean()),
            "first_action_norm_mean_m": float(value[:, 2].mean()),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
