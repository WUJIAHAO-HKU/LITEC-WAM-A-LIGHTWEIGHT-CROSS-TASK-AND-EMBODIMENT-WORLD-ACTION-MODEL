#!/usr/bin/env python3
"""Inspect gripper and EE stage labels in split-safe route training episodes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = json.loads(args.source.read_text())
    root = Path(source["point_cache_root"])
    records = defaultdict(list)
    for row in source["mappings"]:
        if row["source_split"] not in {"train", "offline_val"}:
            continue
        task = row["task"]
        variation = 0 if task == "pick_and_lift" else 1
        index = int(row["new_index"])
        states = np.load(root / task / f"variation{variation}" /
                         f"episode{index}.states.npy", mmap_mode="r")
        points = np.load(root / task / f"variation{variation}" /
                         f"episode{index}.points.npy", mmap_mode="r")
        open_state = np.asarray(states[:, 7]) >= 0.5
        to_closed = np.flatnonzero(open_state[:-1] & ~open_state[1:]) + 1
        to_open = np.flatnonzero(~open_state[:-1] & open_state[1:]) + 1
        kind = ("offline_val" if row["source_split"] == "offline_val"
                else row.get("kind", "original"))
        if len(to_closed):
            contact_xyz = np.asarray(states[int(to_closed[0]), :3])
            first_xyz = np.asarray(points[0, :, :3]) * 0.5 + states[0, :3]
            closest = int(np.linalg.norm(first_xyz - contact_xyz, axis=1).argmin())
            closest_rgb = ((np.asarray(points[0, closest, 3:6]) + 1) * 127.5)
            closest_distance = float(np.linalg.norm(first_xyz[closest] - contact_xyz))
        else:
            closest_rgb, closest_distance = None, None
        records[(task, kind)].append({
            "index": index, "frames": len(states),
            "close_steps": to_closed[:4].tolist(),
            "open_steps": to_open[:4].tolist(),
            "first_close_ee_xyz": (
                np.asarray(states[int(to_closed[0]), :3]).round(3).tolist()
                if len(to_closed) else None
            ),
            "final_ee_xyz": np.asarray(states[-1, :3]).round(3).tolist(),
            "first_frame_nearest_contact_rgb": (
                closest_rgb.round().astype(int).tolist()
                if closest_rgb is not None else None
            ),
            "first_frame_nearest_contact_distance_m": closest_distance,
        })
    for key, values in records.items():
        print(json.dumps({"task": key[0], "kind": key[1], "episodes": len(values),
                          "first_five": values[:5],
                          "without_close": sum(not x["close_steps"] for x in values)}))


if __name__ == "__main__":
    main()
