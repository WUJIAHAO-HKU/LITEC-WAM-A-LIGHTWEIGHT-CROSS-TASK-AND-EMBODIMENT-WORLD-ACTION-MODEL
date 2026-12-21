#!/usr/bin/env python3
"""Compare native teacher action scale with the frozen EI-WAM train statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summary(arrays: list[np.ndarray]) -> dict:
    value = np.concatenate(arrays)
    distance = np.linalg.norm(value[:, :3], axis=1)
    rotation = np.linalg.norm(value[:, 3:6], axis=1)
    return {
        "frames": int(len(value)),
        "position_delta_m_p50_p90_p99_max": [float(x) for x in (
            np.percentile(distance, 50), np.percentile(distance, 90),
            np.percentile(distance, 99), distance.max())],
        "rotation_delta_rad_p50_p90_p99_max": [float(x) for x in (
            np.percentile(rotation, 50), np.percentile(rotation, 90),
            np.percentile(rotation, 99), rotation.max())],
        "gripper_closed_fraction": float(np.mean(value[:, 6] < 0.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    for task in ("pick_and_lift", "slide_cabinet_open"):
        teacher = [np.load(p / "actions.npy") for p in args.converted_root.glob(f"{task}__*")
                   if (p / "metadata.json").is_file()]
        original = [np.load(Path(row.get("absolute_path", Path(manifest["converted_root"]) / row["relative_path"])) / "actions.npy") for row in manifest["episodes"]
                    if row["task"] == task and row["split"] == "train"
                    and int(row["episode_index"]) < 64]
        if not teacher or not original:
            raise ValueError(f"missing teacher/original task data: {task}")
        print(json.dumps({"task": task, "teacher": summary(teacher),
                          "original_expert": summary(original)}))


if __name__ == "__main__":
    main()
