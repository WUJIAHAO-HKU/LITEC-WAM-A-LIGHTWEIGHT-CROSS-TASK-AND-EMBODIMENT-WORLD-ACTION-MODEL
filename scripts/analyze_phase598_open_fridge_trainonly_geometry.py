#!/usr/bin/env python3
"""Audit OpenFridge RGB-D contact gates using optimization episodes 0--63."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    open_fridge_handle_surface_measurement,
    pointcloud_from_depth_and_camera_params,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"
OUT = ROOT / "results/phase598_rlbench_open_fridge_trainonly_geometry/summary.json"
TASK = "open_fridge"


def index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, np.float64)
    return {
        str(q): float(np.quantile(array, q))
        for q in (0.0, 0.05, 0.5, 0.95, 1.0)
    }


def main() -> None:
    route = RLBenchTrajectoryRoute(DATA, (TASK,), max_train_episode_index=63)
    records = []
    missing = []
    for path in route._episode_paths(TASK):
        episode_id = index(path)
        with np.load(path) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            close = np.flatnonzero(gripper < 0.5)
            if not close.size:
                missing.append(episode_id)
                continue
            contact = int(close[0])
            frame = max(0, contact - 5)
            poses = np.asarray(episode["ee_pose"], np.float32)
            approach = poses[contact, :2] - poses[max(0, contact - 20), :2]
            points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][frame],
                episode["wrist_extrinsics"][frame],
                episode["wrist_intrinsics"][frame],
            )
            measurement = open_fridge_handle_surface_measurement(
                episode["wrist_rgb"][frame], points,
                poses[contact, :3], approach,
            )
        if measurement is None:
            missing.append(episode_id)
            continue
        surface, normal, count, cosine, ratio = measurement
        records.append({
            "episode": episode_id,
            "count": int(count),
            "cosine": float(cosine),
            "plane_ratio": float(ratio),
            "surface_xy": [float(value) for value in surface],
            "normal_xy": [float(value) for value in normal],
        })
    stats = route._task_open_fridge_contact_stats(TASK)
    payload = {
        "protocol": {"optimization_episode_indices": [0, 63]},
        "valid_episodes": len(records),
        "missing_episodes": sorted(missing),
        "point_count_quantiles": quantiles([r["count"] for r in records]),
        "normal_cosine_quantiles": quantiles([r["cosine"] for r in records]),
        "plane_ratio_quantiles": quantiles([r["plane_ratio"] for r in records]),
        "contact_statistics": {
            "episodes": stats.episodes,
            "normal_offset": stats.normal_offset,
            "normal_offset_std": stats.normal_offset_std,
            "tangent_offset": stats.tangent_offset,
            "tangent_offset_std": stats.tangent_offset_std,
            "circle_radius": stats.circle_radius,
            "circle_residual": stats.circle_residual,
        },
        "episodes": records,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(OUT)
    print(json.dumps({k: v for k, v in payload.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
