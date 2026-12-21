#!/usr/bin/env python3
"""Strict offline screen for a canonical-frame PutUmbrella geometry adapter."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
    umbrella_body_geometry,
    umbrella_body_grasp_axis_xy,
    umbrella_stand_top_measurement,
)


EPISODE_RE = re.compile(r"episode(\d+)\.npz$")


def canonical(delta_xy: np.ndarray, axis: np.ndarray) -> np.ndarray:
    perpendicular = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    return np.asarray([delta_xy @ axis, delta_xy @ perpendicular], dtype=np.float32)


def world(canonical_xy: np.ndarray, axis: np.ndarray) -> np.ndarray:
    perpendicular = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    return canonical_xy[0] * axis + canonical_xy[1] * perpendicular


def load_examples(root: Path) -> dict[int, dict[str, np.ndarray]]:
    examples: dict[int, dict[str, np.ndarray]] = {}
    pattern = "**/put_umbrella_in_umbrella_stand/**/episode*.npz"
    for path in root.glob(pattern):
        match = EPISODE_RE.search(path.name)
        if match is None:
            continue
        index = int(match.group(1))
        if index > 71 or index in examples:
            continue
        with np.load(path) as episode:
            gripper = np.asarray(episode["gripper"], np.float32)
            close = np.flatnonzero(gripper < 0.5)
            if not close.size:
                continue
            grasp_index = int(close[0])
            release = np.flatnonzero(
                (gripper[:-1] < 0.5) & (gripper[1:] >= 0.5)
            ) + 1
            release = release[release > grasp_index]
            if not release.size:
                continue
            release_index = int(release[0])
            points = pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0],
                episode["front_extrinsics"][0],
                episode["front_intrinsics"][0],
            )
            rgb = np.asarray(episode["front_rgb"][0], np.uint8)
            body = umbrella_body_geometry(rgb, points)
            axis = umbrella_body_grasp_axis_xy(rgb, points)
            stand = umbrella_stand_top_measurement(rgb, points)
            if body is None or axis is None or stand is None:
                continue
            axis = np.asarray(axis, np.float32)
            axis /= max(float(np.linalg.norm(axis)), 1e-8)
            body_centre = np.asarray(body[0], np.float32)
            stand = np.asarray(stand, np.float32)
            grasp = np.asarray(episode["ee_pose"][grasp_index, :3], np.float32)
            release_xyz = np.asarray(episode["ee_pose"][release_index, :3], np.float32)
            body_to_stand = canonical(stand[:2] - body_centre[:2], axis)
            feature = np.asarray([
                body_centre[0], body_centre[1], body_centre[2],
                stand[0], stand[1], stand[2],
                axis[0], axis[1], body_to_stand[0], body_to_stand[1],
                float(body[3]), float(body[4]),
            ], np.float32)
            grasp_offset = np.concatenate((
                canonical(grasp[:2] - body_centre[:2], axis),
                [grasp[2] - body_centre[2]],
            )).astype(np.float32)
            release_offset = np.concatenate((
                canonical(release_xyz[:2] - stand[:2], axis),
                [release_xyz[2] - stand[2]],
            )).astype(np.float32)
            examples[index] = {
                "feature": feature,
                "axis": axis,
                "body": body_centre,
                "stand": stand,
                "grasp": grasp,
                "release": release_xyz,
                "grasp_offset": grasp_offset,
                "release_offset": release_offset,
            }
    return examples


def reconstruct(row: dict[str, np.ndarray], offset: np.ndarray, origin: str) -> np.ndarray:
    centre = row[origin]
    return np.concatenate((
        centre[:2] + world(offset[:2], row["axis"]),
        [centre[2] + offset[2]],
    )).astype(np.float32)


def errors(
    rows: list[dict[str, np.ndarray]], offsets: np.ndarray, target: str, origin: str,
) -> dict:
    prediction = np.stack([
        reconstruct(row, offset, origin) for row, offset in zip(rows, offsets)
    ])
    truth = np.stack([row[target] for row in rows])
    xyz = np.linalg.norm(prediction - truth, axis=1)
    xy = np.linalg.norm(prediction[:, :2] - truth[:, :2], axis=1)
    return {
        "mean_xy_m": float(xy.mean()),
        "median_xy_m": float(np.median(xy)),
        "p90_xy_m": float(np.quantile(xy, 0.9)),
        "mean_xyz_m": float(xyz.mean()),
        "within_10mm": float(np.mean(xy <= 0.010)),
        "within_20mm": float(np.mean(xy <= 0.020)),
        "per_episode_xy_m": [float(value) for value in xy],
    }


def ridge_predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float,
) -> np.ndarray:
    mean = train_x.mean(0, keepdims=True)
    scale = train_x.std(0, keepdims=True)
    scale[scale < 1e-5] = 1.0
    x = (train_x - mean) / scale
    z = (test_x - mean) / scale
    x = np.concatenate((np.ones((len(x), 1)), x), axis=1)
    z = np.concatenate((np.ones((len(z), 1)), z), axis=1)
    penalty = np.eye(x.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ train_y)
    return z @ weights


def route_prediction(
    route: dict[str, np.ndarray], query: dict[str, np.ndarray], *, rigid: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if rigid:
        route_axis = route["axis"]
        query_axis = query["axis"]
        cosine = float(np.clip(route_axis @ query_axis, -1.0, 1.0))
        sine = float(route_axis[0] * query_axis[1] - route_axis[1] * query_axis[0])
        rotation = np.asarray([[cosine, -sine], [sine, cosine]], np.float32)
    else:
        rotation = np.eye(2, dtype=np.float32)
    grasp = route["grasp"].copy()
    grasp[:2] = query["body"][:2] + rotation @ (
        route["grasp"][:2] - route["body"][:2]
    )
    grasp[2] += query["body"][2] - route["body"][2]
    release = route["release"].copy()
    release[:2] = query["stand"][:2] + rotation @ (
        route["release"][:2] - route["stand"][:2]
    )
    release[2] += query["stand"][2] - route["stand"][2]
    return grasp, release


def route_screen(
    train: list[dict[str, np.ndarray]], selection: list[dict[str, np.ndarray]],
) -> dict:
    candidates = []
    for rigid in (False, True):
        for centre_weight in (0.0, 0.25, 1.0):
            for axis_weight in (0.25, 1.0, 4.0):
                for scene_weight in (0.0, 0.25, 1.0, 4.0, 8.0):
                    predictions = []
                    route_indices = []
                    for query in selection:
                        distances = []
                        query_scene = query["stand"][:2] - query["body"][:2]
                        for route in train:
                            axis_angle = float(np.arccos(np.clip(
                                abs(float(route["axis"] @ query["axis"])), 0.0, 1.0
                            )))
                            centre = float(np.linalg.norm(
                                route["body"][:2] - query["body"][:2]
                            ))
                            route_scene = route["stand"][:2] - route["body"][:2]
                            scene = float(np.linalg.norm(route_scene - query_scene))
                            distances.append(
                                centre_weight * centre / 0.10
                                + axis_weight * axis_angle / 0.20
                                + scene_weight * scene / 0.10
                            )
                        index = int(np.argmin(distances))
                        route_indices.append(index)
                        predictions.append(route_prediction(train[index], query, rigid=rigid))
                    grasp_error = np.asarray([
                        np.linalg.norm(prediction[0][:2] - query["grasp"][:2])
                        for prediction, query in zip(predictions, selection)
                    ])
                    release_error = np.asarray([
                        np.linalg.norm(prediction[1][:2] - query["release"][:2])
                        for prediction, query in zip(predictions, selection)
                    ])
                    candidates.append({
                        "rigid": rigid,
                        "centre_weight": centre_weight,
                        "axis_weight": axis_weight,
                        "scene_weight": scene_weight,
                        "mean_grasp_xy_m": float(grasp_error.mean()),
                        "mean_release_xy_m": float(release_error.mean()),
                        "mean_joint_xy_m": float((grasp_error + release_error).mean()),
                        "p90_joint_xy_m": float(np.quantile(grasp_error + release_error, 0.9)),
                        "route_indices_within_detected_train": route_indices,
                    })
    selected = min(
        candidates,
        key=lambda row: (row["mean_joint_xy_m"], row["p90_joint_xy_m"]),
    )
    return {"selected": selected, "all_candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = load_examples(args.data_root)
    missing = sorted(set(range(72)) - set(examples))
    train = [examples[index] for index in range(64) if index in examples]
    selection = [examples[index] for index in range(64, 72) if index in examples]
    if len(train) < 48 or len(selection) < 6:
        raise RuntimeError(
            f"insufficient detected examples train={len(train)} selection={len(selection)} missing={missing}"
        )
    train_x = np.stack([row["feature"] for row in train]).astype(np.float64)
    selection_x = np.stack([row["feature"] for row in selection]).astype(np.float64)
    payload = {
        "schema": "sparseroute-wam.rlbench-put-canonical-geometry-screen.v1",
        "protocol": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "official_validation_used": False,
            "sealed_test_used": False,
        },
        "detected": {"train": len(train), "selection": len(selection), "missing": missing},
        "targets": {},
    }
    for target, origin in (("grasp", "body"), ("release", "stand")):
        key = f"{target}_offset"
        train_y = np.stack([row[key] for row in train]).astype(np.float64)
        constant = np.repeat(np.median(train_y, axis=0, keepdims=True), len(selection), axis=0)
        candidates = [{
            "kind": "canonical_median",
            "metrics": errors(selection, constant, target, origin),
        }]
        for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
            predicted = ridge_predict(train_x, train_y, selection_x, alpha)
            candidates.append({
                "kind": "canonical_ridge",
                "alpha": alpha,
                "metrics": errors(selection, predicted, target, origin),
            })
        selected = dict(min(
            candidates,
            key=lambda row: (
                row["metrics"]["mean_xy_m"], row["metrics"]["p90_xy_m"]
            ),
        ))
        selected["all_candidates"] = candidates
        payload["targets"][target] = selected
    payload["route_screen"] = route_screen(train, selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
