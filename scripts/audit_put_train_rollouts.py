#!/usr/bin/env python3
"""Audit optimization-only PutUmbrella rollout coverage and label quality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TASK = "put_umbrella_in_umbrella_stand"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        for seed_dir in sorted((root / "samples").glob("seed_*")):
            seed = int(seed_dir.name[len("seed_"):])
            if not 730000 <= seed <= 730063:
                raise ValueError(f"non-optimization seed in training export: {seed}")
            frames = []
            for path in sorted(seed_dir.glob("step_*.npz")):
                with np.load(path, allow_pickle=False) as sample:
                    frames.append((
                        int(sample["rollout_step"]),
                        bool(sample["grasped"]),
                        bool(sample["detected"]),
                        float(sample["gripper_command"]),
                        float(sample["surface_to_sensor_distance"]),
                    ))
            if not frames:
                continue
            frames.sort(key=lambda item: item[0])
            result_path = root / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
            result = (
                json.loads(result_path.read_text())["rollouts"][0]
                if result_path.exists() else None
            )
            release_steps = [
                current[0] for previous, current in zip(frames, frames[1:])
                if previous[3] < 0.5 <= current[3]
            ]
            grasped = [frame for frame in frames if frame[1]]
            detected = [frame for frame in frames if frame[2]]
            row = {
                "seed": seed,
                "finished": result is not None,
                "success": None if result is None else bool(result["success"]),
                "error": None if result is None else result["error"],
                "frames": len(frames),
                "grasped_frames": len(grasped),
                "detected_frames": len(detected),
                "grasped_detected_frames": sum(frame[1] and frame[2] for frame in frames),
                "first_release_transition": release_steps[0] if release_steps else None,
                "release_transition_count": len(release_steps),
                "min_grasped_surface_distance_mm": (
                    round(1000 * min(frame[4] for frame in grasped), 2)
                    if grasped else None
                ),
            }
            rows.append(row)
            print(json.dumps(row))
    finished = [row for row in rows if row["finished"]]
    summary = {
        "seeds_present": len(rows),
        "seeds_finished": len(finished),
        "successes": sum(row["success"] for row in finished),
        "frames": sum(row["frames"] for row in rows),
        "detected_frames": sum(row["detected_frames"] for row in rows),
        "grasped_detected_frames": sum(row["grasped_detected_frames"] for row in rows),
        "detected_seeds": sum(row["detected_frames"] > 0 for row in rows),
        "errors": sum(row["error"] is not None for row in finished),
    }
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main()
