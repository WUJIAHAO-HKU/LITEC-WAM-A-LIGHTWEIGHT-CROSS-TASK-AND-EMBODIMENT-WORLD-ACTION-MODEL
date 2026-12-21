#!/usr/bin/env python3
"""Audit train/offline-val visibility of demonstration contact poses.

This is a data/representation diagnostic, never an inference-time oracle.
Only source-declared train and offline-selection episodes are accepted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(values: list[float]) -> dict:
    a = np.asarray(values, np.float64)
    return {
        "count": int(len(a)),
        "mean_m": float(np.mean(a)) if len(a) else None,
        "p50_m": float(np.median(a)) if len(a) else None,
        "p90_m": float(np.percentile(a, 90)) if len(a) else None,
        "fraction_within_60mm": float(np.mean(a <= 0.06)) if len(a) else None,
        "fraction_within_120mm": float(np.mean(a <= 0.12)) if len(a) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--task", default="slide_cabinet_open")
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    if (source.get("official_validation_used") is not False
            or source.get("sealed_test_used") is not False):
        raise ValueError("source is not split-safe")
    point_root = Path(source["point_cache_root"])
    distances = {split: {"near_contact": [], "all_precontact": []}
                 for split in ("train", "offline_val")}
    episodes = {"train": 0, "offline_val": 0}
    for row in source["mappings"]:
        if row["task"] != args.task:
            continue
        split = row["source_split"]
        if split not in distances:
            raise ValueError(f"unexpected split: {split}")
        variation = int(row.get("variation", 1))
        index = int(row["new_index"])
        root = point_root / args.task / f"variation{variation}"
        points = np.load(root / f"episode{index}.points.npy", mmap_mode="r")
        states = np.load(root / f"episode{index}.states.npy", mmap_mode="r")
        minimum = int(row.get("min_training_timestep", 0))
        if (len(states) != len(points) or points.shape[1:] != (512, 8)
                or states.shape[1] != 8):
            raise ValueError(f"bad cached episode {index}")
        open_state = states[:, 7] >= 0.5
        if not open_state[minimum]:
            continue
        closing = np.flatnonzero(open_state[:-1] & ~open_state[1:]) + 1
        closing = closing[closing > minimum]
        if not len(closing):
            continue
        contact_index = int(closing[0])
        contact_xyz = np.asarray(states[contact_index, :3], np.float32)
        episodes[split] += 1
        for step in range(minimum, contact_index):
            relative_contact = contact_xyz - states[step, :3]
            relative_points = np.asarray(points[step, :, :3], np.float32) * 0.5
            nearest = float(np.min(np.linalg.norm(
                relative_points - relative_contact[None], axis=1)))
            distances[split]["all_precontact"].append(nearest)
            if contact_index - step <= 24:
                distances[split]["near_contact"].append(nearest)
    print(json.dumps({
        "schema": "sparseroute-wam.contact-anchor-visibility-audit.v1",
        "task": args.task,
        "grid_size": 16,
        "episodes": episodes,
        "statistics": {split: {name: summarize(values)
                               for name, values in groups.items()}
                       for split, groups in distances.items()},
        "official_validation_used": False,
        "sealed_test_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
