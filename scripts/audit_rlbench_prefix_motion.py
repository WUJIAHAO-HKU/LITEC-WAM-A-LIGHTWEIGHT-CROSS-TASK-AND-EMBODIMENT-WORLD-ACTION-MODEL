#!/usr/bin/env python3
"""Summarize policy-visible robot motion from saved RLBench prefix traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    output = []
    for directory in args.trace_dirs:
        rows = []
        for path in sorted(directory.glob("step_*.npz")):
            with np.load(path, allow_pickle=False) as sample:
                rows.append((int(path.stem.split("_")[-1]),
                             sample["ee_pose"][:3].copy(),
                             sample["requested_action"][:3].copy(),
                             float(sample["qpos"][-1]),
                             float(sample["requested_action"][-1])))
        if not rows:
            continue
        steps = np.array([r[0] for r in rows])
        ee = np.stack([r[1] for r in rows])
        requested = np.stack([r[2] for r in rows])
        gripper = np.array([r[3] for r in rows])
        requested_gripper = np.array([r[4] for r in rows])
        anchors = [0, 20, 40, 80, 120, 160, 200, 239]
        output.append({
            "trace_dir": str(directory),
            "frames": len(rows),
            "step_range": [int(steps.min()), int(steps.max())],
            "ee_start_xyz": ee[0].round(4).tolist(),
            "ee_end_xyz": ee[-1].round(4).tolist(),
            "ee_path_length_m": round(float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum()), 4),
            "ee_net_displacement_m": round(float(np.linalg.norm(ee[-1] - ee[0])), 4),
            "ee_axis_range_m": np.ptp(ee, axis=0).round(4).tolist(),
            "request_first_action_delta_median_m": np.median(
                np.linalg.norm(requested - ee, axis=1)).round(5).item(),
            "actual_gripper_closed_frames": int((gripper < 0.5).sum()),
            "requested_gripper_closed_frames": int((requested_gripper < 0.5).sum()),
            "anchors": [{"step": int(steps[min(a, len(rows) - 1)]),
                         "ee_xyz": ee[min(a, len(rows) - 1)].round(4).tolist(),
                         "requested_xyz": requested[min(a, len(rows) - 1)].round(4).tolist()}
                        for a in anchors if a < len(rows)],
        })
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
