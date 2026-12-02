#!/usr/bin/env python3
"""Audit gripper transitions in train-only on-policy recovery demonstrations.

This is descriptive only: it does not load evaluation rollouts or train a model.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def describe_episode(directory: Path) -> dict | None:
    metadata_path = directory / "metadata.json"
    actions_path = directory / "actions.npy"
    if not metadata_path.is_file() or not actions_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("split") != "train" or metadata.get("benchmark_evaluation") is not False:
        return None
    actions = np.load(actions_path, allow_pickle=False)
    if actions.ndim != 2 or actions.shape[1] < 7:
        raise ValueError(f"invalid actions in {directory}: {actions.shape}")
    prefix = int(metadata.get("onpolicy_prefix_steps", 0))
    if not 0 <= prefix < len(actions):
        raise ValueError(f"invalid prefix in {directory}: {prefix}, {len(actions)}")
    gripper = actions[:, -1]
    closed = gripper < 0.5
    expert_closed_indices = np.flatnonzero(closed[prefix:])
    return {
        "episode": directory.name,
        "task": metadata.get("task"),
        "origin": metadata.get("origin_train_episode_index"),
        "prefix": prefix,
        "frames": len(actions),
        "expert_frames": len(actions) - prefix,
        "prefix_closed_frames": int(closed[:prefix].sum()),
        "expert_closed_frames": int(closed[prefix:].sum()),
        "expert_first_close_offset": int(expert_closed_indices[0]) if len(expert_closed_indices) else None,
        "expert_final_success": metadata.get("expert_final_success"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("actions.npy")):
            row = describe_episode(path.parent)
            if row is not None:
                row["root"] = root.name
                rows.append(row)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["root"], row["task"], row["prefix"])].append(row)
    summary = []
    for (root, task, prefix), group in sorted(grouped.items()):
        close_offsets = [r["expert_first_close_offset"] for r in group if r["expert_first_close_offset"] is not None]
        summary.append({
            "root": root,
            "task": task,
            "prefix": prefix,
            "episodes": len(group),
            "expert_successes": sum(r["expert_final_success"] is True for r in group),
            "expert_ever_closed": len(close_offsets),
            "expert_first_close_offset_median": float(np.median(close_offsets)) if close_offsets else None,
            "expert_first_close_offset_range": [min(close_offsets), max(close_offsets)] if close_offsets else None,
            "expert_closed_frame_fraction": round(
                sum(r["expert_closed_frames"] for r in group) /
                sum(r["expert_frames"] for r in group), 5),
        })
    print(json.dumps({"summary": summary, "episodes": rows}, indent=2))


if __name__ == "__main__":
    main()
