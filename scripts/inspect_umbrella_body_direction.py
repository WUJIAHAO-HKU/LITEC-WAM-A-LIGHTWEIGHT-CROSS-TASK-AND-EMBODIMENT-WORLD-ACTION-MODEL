#!/usr/bin/env python3
"""Train-only diagnostic: can RGB-D body asymmetry identify the grasp end?"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


PAPER = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = PAPER / "src/sparseroute_wam/models/rlbench_trajectory_route.py"
DATA = PAPER / "data/rlbench_mt15_rgbd_pilot/put_umbrella_in_umbrella_stand/variation0"
SPEC = importlib.util.spec_from_file_location("rlbench_trajectory_route", SOURCE)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def selected_component(rgb: np.ndarray, points: np.ndarray):
    rgbf = rgb.astype(np.float32)
    grey = rgbf.mean(axis=-1)
    chroma = rgbf.max(axis=-1) - rgbf.min(axis=-1)
    yy = np.indices(grey.shape)[0]
    finite = np.all(np.isfinite(points), axis=-1)
    scale_x, scale_y = rgb.shape[1] / 128.0, rgb.shape[0] / 128.0
    area_scale = scale_x * scale_y
    mask = (
        (grey >= 28.0) & (grey <= 115.0) & (chroma <= 20.0) & finite &
        (points[..., 2] >= 0.925) & (points[..., 2] <= 1.035) &
        (yy >= int(np.floor(25.0 * scale_y))) &
        (yy <= int(np.ceil(118.0 * scale_y)))
    )
    candidates = []
    for component in MODULE._binary_components(mask):
        if not max(3, int(np.floor(18.0 * area_scale))) <= len(component) <= max(20, int(np.ceil(900.0 * area_scale))):
            continue
        world = points[component[:, 0], component[:, 1]]
        if float(np.ptp(world[:, 2])) > 0.075:
            continue
        xy = world[:, :2]
        centred = xy - xy.mean(axis=0, keepdims=True)
        covariance = centred.T @ centred / max(len(xy) - 1, 1)
        values, vectors = np.linalg.eigh(covariance)
        ratio = float(max(values[-1], 0.0) / max(values[0], 1e-6))
        if ratio < 1.8 or np.sqrt(max(float(values[-1]), 0.0)) < 0.010:
            continue
        axis = vectors[:, -1]
        if axis[0] < 0.0 or (abs(float(axis[0])) < 1e-6 and axis[1] < 0.0):
            axis = -axis
        candidates.append((len(component) * min(ratio, 12.0), component, world, axis))
    return None if not candidates else max(candidates, key=lambda row: row[0])


def features(rgb: np.ndarray, component: np.ndarray, world: np.ndarray, axis: np.ndarray):
    projection = (world[:, :2] - world[:, :2].mean(0)) @ axis
    scale = max(float(np.std(projection)), 1e-6)
    skew = float(np.mean((projection / scale) ** 3))
    low_cut, high_cut = np.quantile(projection, [0.30, 0.70])
    low, high = projection <= low_cut, projection >= high_cut
    pixels = rgb[component[:, 0], component[:, 1]].astype(np.float32)
    perp = np.asarray([-axis[1], axis[0]], np.float32)
    transverse = (world[:, :2] - world[:, :2].mean(0)) @ perp

    def end(mask):
        values = projection[mask]
        colours = pixels[mask]
        return np.asarray([
            mask.sum(), np.std(transverse[mask]), np.mean(world[mask, 2]),
            np.mean(colours[:, 0]), np.mean(colours[:, 1]), np.mean(colours[:, 2]),
            np.mean(colours.max(1) - colours.min(1)),
            np.ptp(values), np.mean(component[mask, 0]), np.mean(component[mask, 1]),
        ], np.float32)

    return skew, end(low), end(high)


def main():
    rows = []
    differences = []
    labels = []
    for index in range(80):
        path = DATA / f"episode{index}.npz"
        with np.load(path) as episode:
            rgb = episode["front_rgb"][0]
            points = MODULE.pointcloud_from_depth_and_camera_params(
                episode["front_depth"][0], episode["front_extrinsics"][0], episode["front_intrinsics"][0]
            )
            selected = selected_component(rgb, points)
            if selected is None:
                continue
            _, component, world, axis = selected
            skew, low, high = features(rgb, component, world, axis)
            gripper = episode["gripper"]
            close = np.flatnonzero(gripper < 0.5)
            grasp_index = int(close[0]) if len(close) else len(gripper) // 2
            centre = np.median(world, axis=0)
            grasp_projection = float((episode["ee_pose"][grasp_index, :2] - centre[:2]) @ axis)
        label = 1 if grasp_projection >= 0.0 else -1
        difference = high - low
        differences.append(difference)
        labels.append(label)
        rows.append({"episode": index, "skew": skew, "label": label, "grasp_projection": grasp_projection, "difference": difference.tolist()})
    x = np.stack(differences)
    y = np.asarray(labels, np.float32)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-5)
    z = (x - mean) / scale
    weight = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 4.0, z.T @ y)
    score = z @ weight
    accuracy = float(np.mean(np.sign(score) == y))
    skew_accuracy = float(np.mean(np.sign([row["skew"] for row in rows]) == y))
    print(json.dumps({
        "count": len(rows), "positive": int((y > 0).sum()),
        "ridge_train_accuracy": accuracy, "skew_train_accuracy": skew_accuracy,
        "mean": mean.tolist(), "scale": scale.tolist(), "weight": weight.tolist(),
        "score_margin_quantiles": np.quantile(np.abs(score), [0, .1, .25, .5, .75, .9, 1]).tolist(),
        "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
