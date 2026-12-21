#!/usr/bin/env python3
"""Fit train-route carry offsets and select bounded Plug endpoint compensation."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
    quaternion_rotation_matrix_xyzw,
)
from sparseroute_wam.models.plug_carry_offset import silver_plug_tip_measurement


TASK = "plug_charger_in_power_supply"


def episode_index(path: Path) -> int:
    match = re.fullmatch(r"episode(\d+)\.npz", path.name)
    if match is None:
        raise ValueError(path)
    return int(match.group(1))


def release_index(gripper: np.ndarray) -> int:
    gripper = np.asarray(gripper, np.float32)
    release = np.flatnonzero((gripper[:-1] < 0.5) & (gripper[1:] >= 0.5))
    return int(release[0]) if release.size else len(gripper) - 1


def observed_carry_local(episode: np.lib.npyio.NpzFile) -> tuple[np.ndarray | None, int]:
    gripper = np.asarray(episode["gripper"], np.float32)
    pose = np.asarray(episode["ee_pose"], np.float32)
    close = np.flatnonzero(gripper < 0.5)
    if not close.size:
        return None, 0
    start = int(close[0]) + 4
    stop = min(release_index(gripper) - 4, start + 44, len(pose) - 1)
    if stop < start:
        return None, 0
    indices = np.unique(np.linspace(start, stop, min(12, stop - start + 1)).astype(int))
    offsets = []
    for index in indices:
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][index],
            episode["wrist_extrinsics"][index],
            episode["wrist_intrinsics"][index],
        )
        center = silver_plug_tip_measurement(
            episode["wrist_rgb"][index], points, pose[index, :3]
        )
        if center is not None:
            rotation = quaternion_rotation_matrix_xyzw(pose[index, 3:7])
            offsets.append((rotation.T @ (center - pose[index, :3])).astype(np.float32))
    if not offsets:
        return None, 0
    values = np.stack(offsets)
    median = np.median(values, axis=0)
    residual = np.linalg.norm(values - median, axis=1)
    kept = values[residual <= max(0.008, float(np.median(residual)) * 2.5)]
    return np.median(kept, axis=0).astype(np.float32), len(kept)


def bounded_correction(delta: np.ndarray, cap: float, axes: str) -> np.ndarray:
    value = np.asarray(delta, np.float64).copy()
    if axes == "xy":
        value[2] = 0.0
    norm = float(np.linalg.norm(value))
    if norm > cap:
        value *= cap / max(norm, 1e-9)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    examples = {}
    carry_offsets = np.full((72, 3), np.nan, np.float32)
    carry_samples = np.zeros(72, np.int64)
    for path in args.data_root.glob(f"{TASK}/variation0/episode*.npz"):
        index = episode_index(path)
        if index > 71:
            continue
        with np.load(path) as episode:
            front_points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
            )
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][0], episode["wrist_extrinsics"][0], episode["wrist_intrinsics"][0]
            )
            offset, samples = observed_carry_local(episode)
            if offset is not None:
                carry_offsets[index] = offset
                carry_samples[index] = samples
            endpoint = np.asarray(
                episode["ee_pose"][release_index(episode["gripper"]), :3], np.float64
            )
            examples[index] = (
                np.asarray(episode["front_rgb"][0]), front_points,
                np.asarray(episode["wrist_rgb"][0]), wrist_points, endpoint,
            )
    if set(examples) != set(range(72)):
        raise RuntimeError(f"missing train/selection episodes: {sorted(set(range(72)) - set(examples))}")

    route = RLBenchTrajectoryRoute(
        args.data_root, (TASK,), max_train_episode_index=63, max_route_candidates=3
    )
    rows = []
    for index in range(64, 72):
        rgb, points, wrist_rgb, wrist_points, target = examples[index]
        selected = route.select(TASK, rgb, wrist_rgb, points, wrist_points)
        selected_index = episode_index(selected.path)
        selected_release = release_index(selected.gripper)
        baseline = (
            selected.ee_pose[selected_release, :3] + selected.final_translation_offset
        ).astype(np.float64)
        valid = bool(
            np.all(np.isfinite(carry_offsets[index]))
            and np.all(np.isfinite(carry_offsets[selected_index]))
        )
        release_rotation = quaternion_rotation_matrix_xyzw(
            selected.ee_pose[selected_release, 3:7]
        )
        rows.append({
            "episode": index, "selected_route": selected_index,
            "target": target, "baseline": baseline, "carry_valid": valid,
            "raw_correction": (
                release_rotation @ (
                    carry_offsets[selected_index].astype(np.float64)
                    - carry_offsets[index].astype(np.float64)
                )
                if valid else np.zeros(3, np.float64)
            ),
        })
        route.reset()

    candidate_grid = []
    for axes in ("xy", "xyz"):
        for cap in (0.01, 0.02, 0.03, 0.04, 0.05, 0.06):
            errors = []
            for row in rows:
                correction = bounded_correction(row["raw_correction"], cap, axes)
                errors.append(float(np.linalg.norm(row["baseline"] + correction - row["target"])))
            candidate_grid.append({
                "axes": axes, "max_runtime_shift_m": cap,
                "mean_endpoint_error_m": float(np.mean(errors)),
                "median_endpoint_error_m": float(np.median(errors)),
                "p90_endpoint_error_m": float(np.quantile(errors, 0.9)),
            })
    best = min(candidate_grid, key=lambda value: (value["mean_endpoint_error_m"], value["p90_endpoint_error_m"]))
    baseline_errors = [float(np.linalg.norm(row["baseline"] - row["target"])) for row in rows]
    selected_errors = []
    for row in rows:
        correction = bounded_correction(
            row["raw_correction"], float(best["max_runtime_shift_m"]), str(best["axes"])
        )
        selected_errors.append(float(np.linalg.norm(row["baseline"] + correction - row["target"])))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        schema=np.asarray("sparseroute-wam.rlbench-plug-carry-offset.v2"),
        route_episode_indices=np.arange(64, dtype=np.int64),
        route_carry_local_offsets=carry_offsets[:64], route_carry_samples=carry_samples[:64],
        correction_axes=np.asarray(str(best["axes"])),
        max_runtime_shift_m=np.asarray(float(best["max_runtime_shift_m"]), np.float32),
        optimization_episode_indices=np.asarray([0, 63], np.int64),
        selection_episode_indices=np.asarray([64, 71], np.int64),
        official_validation_used=np.asarray(False), sealed_test_used=np.asarray(False),
    )
    report = {
        "schema": "sparseroute-wam.rlbench-phase722-plug-carry-offset-fit.v2",
        "artifact": str(args.output), "selected": best,
        "train_route_offsets_available": int(np.all(np.isfinite(carry_offsets[:64]), axis=1).sum()),
        "selection_query_offsets_available": int(np.all(np.isfinite(carry_offsets[64:]), axis=1).sum()),
        "selection_correctable_episodes": int(sum(row["carry_valid"] for row in rows)),
        "selection_baseline_mean_endpoint_error_m": float(np.mean(baseline_errors)),
        "selection_corrected_mean_endpoint_error_m": float(np.mean(selected_errors)),
        "selection_baseline_errors_m": baseline_errors,
        "selection_corrected_errors_m": selected_errors,
        "selection_rows": [
            {
                "episode": row["episode"], "selected_route": row["selected_route"],
                "carry_valid": row["carry_valid"],
                "raw_correction_m": row["raw_correction"].tolist(),
            }
            for row in rows
        ],
        "candidate_grid": candidate_grid,
        "official_validation_used": False, "sealed_test_used": False,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
