#!/usr/bin/env python3
"""Compare a failed rollout's executed grasp with successful train contacts."""

import json
from pathlib import Path

import numpy as np


ROOT = Path("/root/blockdata1/eiwam_rlbench_data/phase1779_dual_task_anchor_recovery")
SOURCE = json.loads((ROOT / "source.json").read_text())
DIAGNOSTIC = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1797_wamcontext_slide72_256_diagnostic/diagnostics/"
    "slide_cabinet_open_seed730072_step0150.npz"
)


def quaternion_angle(a: np.ndarray, b: np.ndarray) -> float:
    dot = abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(2 * np.arccos(np.clip(dot, 0, 1)))


with np.load(DIAGNOSTIC) as data:
    observed = np.asarray(data["state"][:7], np.float32)
rows = []
for row in SOURCE["mappings"]:
    if row["task"] != "slide_cabinet_open" or row["source_split"] != "train":
        continue
    index = int(row["new_index"])
    states = np.load(ROOT / "point_cache/slide_cabinet_open/variation1"
                     / f"episode{index}.states.npy", mmap_mode="r")
    open_state = states[:, 7] >= 0.5
    close = np.flatnonzero(open_state[:-1] & ~open_state[1:]) + 1
    close = close[close > int(row.get("min_training_timestep", 0))]
    if not len(close):
        continue
    pose = np.asarray(states[int(close[0]), :7], np.float32)
    rows.append({
        "index": index, "kind": row.get("kind", "original"),
        "xyz_distance_m": float(np.linalg.norm(pose[:3] - observed[:3])),
        "orientation_error_rad": quaternion_angle(pose[3:7], observed[3:7]),
        "pose_xyz": pose[:3].tolist(), "pose_quat": pose[3:7].tolist(),
    })
rows.sort(key=lambda value: value["xyz_distance_m"])
print(json.dumps({
    "model_close_pose": observed.tolist(),
    "train_success_contacts": len(rows),
    "contact_xyz_mean": np.mean([row["pose_xyz"] for row in rows], axis=0).tolist(),
    "nearest": rows[:8],
    "median_xyz_distance_m": float(np.median([row["xyz_distance_m"] for row in rows])),
    "median_orientation_error_rad": float(np.median(
        [row["orientation_error_rad"] for row in rows])),
}, indent=2))
