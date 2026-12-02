#!/usr/bin/env python3
"""Calibrate slide completion gates from optimization episodes 0--63 only."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
    silver_cabinet_handle_candidates,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot/slide_cabinet_open"
OUT = ROOT / "results/phase586_rlbench_slide_trainonly_completion/summary.json"


def episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def points(data, prefix: str, index: int) -> np.ndarray:
    return pointcloud_from_depth_and_camera_params(
        np.asarray(data[f"{prefix}_depth"][index], np.float32),
        np.asarray(data[f"{prefix}_extrinsics"][index], np.float32),
        np.asarray(data[f"{prefix}_intrinsics"][index], np.float32),
    )


def nearest_center(candidates, reference: np.ndarray) -> np.ndarray | None:
    if not candidates:
        return None
    centers = np.stack([candidate[0] for candidate in candidates])
    distances = np.linalg.norm(centers - reference[None], axis=1)
    index = int(np.argmin(distances))
    return centers[index] if float(distances[index]) <= 0.12 else None


def main() -> None:
    values = []
    missing = []
    route = RLBenchTrajectoryRoute(
        DATA.parent, ("slide_cabinet_open",), max_train_episode_index=63
    )
    paths = route._episode_paths("slide_cabinet_open")
    initial_centers, _ = route._task_slide_handle_training("slide_cabinet_open")
    for path, initial in zip(paths, initial_centers):
        index = episode_index(path)
        with np.load(path) as data:
            gripper = np.asarray(data["gripper"], np.float32)
            pose = np.asarray(data["ee_pose"], np.float32)
            close = np.flatnonzero((gripper[1:] < 0.5) & (gripper[:-1] >= 0.5)) + 1
            opened = np.flatnonzero((gripper[1:] >= 0.5) & (gripper[:-1] < 0.5)) + 1
            if not close.size or not np.any(opened > close[0]):
                missing.append(index)
                continue
            grasp = int(close[0])
            release = int(opened[opened > grasp][0]) - 1
            release_candidates = silver_cabinet_handle_candidates(
                data["wrist_rgb"][release], points(data, "wrist", release)
            )
            terminal = nearest_center(release_candidates, pose[release, :3])
            if not np.all(np.isfinite(initial)) or terminal is None:
                missing.append(index)
                continue
            values.append({
                "episode": index,
                "release_displacement_m": float(np.linalg.norm(terminal - initial)),
                "release_handle_to_ee_m": float(np.linalg.norm(terminal - pose[release, :3])),
            })
    displacement = np.asarray([item["release_displacement_m"] for item in values])
    handle_to_ee = np.asarray([item["release_handle_to_ee_m"] for item in values])
    quantiles = [0.0, 0.05, 0.5, 0.95, 1.0]
    payload = {
        "protocol": {"optimization_episode_indices": [0, 63]},
        "valid_episodes": len(values),
        "missing_episodes": sorted(missing),
        "release_displacement_quantiles_m": {
            str(q): float(np.quantile(displacement, q)) for q in quantiles
        },
        "release_handle_to_ee_quantiles_m": {
            str(q): float(np.quantile(handle_to_ee, q)) for q in quantiles
        },
        "episodes": values,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(OUT)
    print(json.dumps({key: value for key, value in payload.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
