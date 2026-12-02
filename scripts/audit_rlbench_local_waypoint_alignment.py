#!/usr/bin/env python3
"""Measure whether a terminal-pose direction misses intermediate manipulation stages.

Reads train-only demonstrated end-effector poses. No evaluation labels or objects
are used. The 16-step waypoint is diagnostic, not an inference-time replay target.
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
    parser.add_argument("--horizon", type=int, default=16)
    args = parser.parse_args()
    if args.horizon < 1:
        raise ValueError("horizon must be positive")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    converted_root = Path(manifest["converted_root"])
    by_task: dict[tuple[str, str], list[tuple[float, float, float]]] = defaultdict(list)
    for row in manifest["episodes"]:
        if row["split"] != "train" or row["task"] not in args.tasks:
            continue
        episode = Path(row.get("absolute_path", converted_root / row["relative_path"]))
        ee = np.load(episode / "ee_pose.npy", mmap_mode="r")[:, :3]
        start = int(row.get("min_training_timestep", 0))
        if start + args.horizon >= len(ee):
            continue
        times = np.arange(start, len(ee) - args.horizon, args.horizon)
        local = ee[times + args.horizon] - ee[times]
        terminal = ee[-1] - ee[times]
        local_norm = np.linalg.norm(local, axis=-1)
        terminal_norm = np.linalg.norm(terminal, axis=-1)
        valid = (local_norm > 0.005) & (terminal_norm > 0.005)
        cosine = (local[valid] * terminal[valid]).sum(-1) / (
            local_norm[valid] * terminal_norm[valid]
        )
        source = "recovery" if row["episode_index"] >= 3000 else "original"
        by_task[(row["task"], source)].extend(
            (float(c), float(l), float(t))
            for c, l, t in zip(cosine, local_norm[valid], terminal_norm[valid])
        )
    result = {}
    for (task, source), rows in sorted(by_task.items()):
        array = np.asarray(rows)
        result[f"{task}/{source}"] = {
            "sampled_states": len(rows),
            "local_vs_terminal_cosine_mean": round(float(array[:, 0].mean()), 4),
            "opposite_direction_fraction": round(float((array[:, 0] < 0).mean()), 4),
            "near_orthogonal_fraction": round(float((np.abs(array[:, 0]) < 0.3).mean()), 4),
            "local_16step_distance_m_median": round(float(np.median(array[:, 1])), 4),
            "remaining_terminal_distance_m_median": round(float(np.median(array[:, 2])), 4),
        }
    print(json.dumps({"horizon": args.horizon, "results": result}, indent=2))


if __name__ == "__main__":
    main()
