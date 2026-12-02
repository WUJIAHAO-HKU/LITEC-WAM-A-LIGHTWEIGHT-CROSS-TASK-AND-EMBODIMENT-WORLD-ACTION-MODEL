#!/usr/bin/env python3
"""Compare train-source on-policy EE path with its expert demonstration path.

This never supplies an expert trajectory to the deployed policy. Time-matched
and nearest-path distances are separate so tempo errors are not called geometry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--origin-train-index", type=int, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    matches = [row for row in manifest["episodes"]
               if row["task"] == args.task and row["split"] == "train"
               and int(row["episode_index"]) == args.origin_train_index]
    if len(matches) != 1:
        raise ValueError("train source is absent or ambiguous")
    row = matches[0]
    episode = Path(row.get("absolute_path", Path(manifest["converted_root"]) / row["relative_path"]))
    expert = np.load(episode / "ee_pose.npy", allow_pickle=False)[:, :3]
    actions = np.load(episode / "actions.npy", allow_pickle=False)
    closed = np.flatnonzero(actions[:, 6] < 0.5)
    if not len(closed):
        raise ValueError("expert has no gripper-close phase")
    first_close = int(closed[0])
    traces = sorted(args.trace_dir.glob("step_*.npz"))
    if not traces:
        raise ValueError("no policy-visible prefix traces")
    steps, actual = [], []
    for path in traces:
        with np.load(path, allow_pickle=False) as value:
            steps.append(int(path.stem.split("_")[-1]))
            actual.append(value["ee_pose"][:3].copy())
    steps = np.asarray(steps)
    actual = np.stack(actual)
    if steps[0] != 1 or np.any(np.diff(steps) != 1):
        raise ValueError("prefix trace is incomplete or not sequential")
    same_time = expert[np.minimum(steps - 1, len(expert) - 1)]
    error = np.linalg.norm(actual - same_time, axis=-1)
    preclose = expert[:first_close + 1]
    path_distance = np.linalg.norm(actual[:, None] - preclose[None], axis=-1)
    nearest_preclose = path_distance.min(axis=1)
    nearest_index = path_distance.argmin(axis=1)
    anchors = []
    for step in (1, 20, 40, 60, 80, 120, 160, 200, 240):
        if step > steps[-1]:
            continue
        index = step - 1
        anchors.append({
            "step": step,
            "policy_ee_xyz": actual[index].round(4).tolist(),
            "same_time_expert_ee_xyz": same_time[index].round(4).tolist(),
            "same_time_distance_mm": round(float(error[index] * 1000), 2),
            "nearest_pregrasp_path_distance_mm": round(float(nearest_preclose[index] * 1000), 2),
            "nearest_expert_frame": int(nearest_index[index]),
        })
    print(json.dumps({
        "schema": "sparseroute-wam.rlbench-policy-expert-path-audit.v1",
        "train_source_only": True,
        "task": args.task,
        "origin_train_index": args.origin_train_index,
        "policy_frames": len(actual),
        "expert_first_gripper_close_frame": first_close,
        "policy_to_expert_close_pose_mm": round(float(
            np.linalg.norm(actual[-1] - expert[first_close]) * 1000), 2),
        "time_matched_distance_median_mm": round(float(np.median(error) * 1000), 2),
        "nearest_pregrasp_path_distance_median_mm": round(float(
            np.median(nearest_preclose) * 1000), 2),
        "anchors": anchors,
    }, indent=2))


if __name__ == "__main__":
    main()
