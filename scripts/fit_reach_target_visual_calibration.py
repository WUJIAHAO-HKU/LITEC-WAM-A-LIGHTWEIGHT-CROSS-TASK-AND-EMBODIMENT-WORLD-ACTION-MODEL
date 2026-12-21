#!/usr/bin/env python3
"""Fit a train-only RGB grounding head for RLBench ``reach_target``.

The head deliberately stays tiny: a strict red-blob detector produces a world
ray and a ridge regressor estimates distance along that ray. Exact simulator
state is used only as a training/validation label and is never a runtime input.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image


def red_target_measurement(image: np.ndarray) -> dict[str, float]:
    rgb = np.asarray(image, dtype=np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    strict = (
        (red >= 150.0)
        & (green <= 50.0)
        & (blue <= 50.0)
        & (red >= green * 1.5)
        & (red >= blue * 1.5)
    )
    broad = (
        (red >= 40.0)
        & (green <= 50.0)
        & (blue <= 50.0)
        & (red >= green * 1.2 + 5.0)
        & (red >= blue * 1.2 + 5.0)
    )
    if int(strict.sum()) < 4:
        raise ValueError("red target is not visible in the front image")
    # Grow only the broad red component that contains the most strict-red core
    # pixels. This recovers anti-aliased/dark sphere edges without including
    # disconnected reddish wood in the scene.
    seen = np.zeros(broad.shape, dtype=bool)
    best_component: list[tuple[int, int]] = []
    best_overlap = -1
    height, width = broad.shape
    for seed_y, seed_x in zip(*np.nonzero(strict)):
        if seen[seed_y, seed_x] or not broad[seed_y, seed_x]:
            continue
        component = [(int(seed_y), int(seed_x))]
        seen[seed_y, seed_x] = True
        for y, x in component:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if (
                        0 <= yy < height
                        and 0 <= xx < width
                        and broad[yy, xx]
                        and not seen[yy, xx]
                    ):
                        seen[yy, xx] = True
                        component.append((yy, xx))
        overlap = sum(bool(strict[y, x]) for y, x in component)
        if overlap > best_overlap:
            best_component, best_overlap = component, overlap
    mask = np.zeros(broad.shape, dtype=bool)
    for y, x in best_component:
        mask[y, x] = True
    ys, xs = np.nonzero(mask)
    if xs.size < 4:
        raise ValueError("red target is not visible in the front image")
    return {
        "pixel_u": float(xs.mean()),
        "pixel_v": float(ys.mean()),
        "u": float(xs.mean() / max(width - 1, 1) * 2.0 - 1.0),
        "v": float(ys.mean() / max(height - 1, 1) * 2.0 - 1.0),
        "area_pixels": float(xs.size),
        "area_fraction": float(xs.size / (height * width)),
        "spread_x": float(xs.std() / max(width - 1, 1)),
        "spread_y": float(ys.std() / max(height - 1, 1)),
    }


def depth_features(measurement: dict[str, float]) -> np.ndarray:
    u, v = measurement["u"], measurement["v"]
    area = max(measurement["area_fraction"], 1e-8)
    return np.asarray(
        [
            1.0,
            1.0 / np.sqrt(area),
            np.log(area),
            u,
            v,
            u * u,
            u * v,
            v * v,
            measurement["spread_x"],
            measurement["spread_y"],
        ],
        dtype=np.float64,
    )


def camera_ray(
    measurement: dict[str, float], intrinsics: np.ndarray, extrinsics: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pixel = np.asarray(
        [measurement["pixel_u"], measurement["pixel_v"], 1.0], dtype=np.float64
    )
    camera_direction = np.linalg.solve(intrinsics, pixel)
    world_direction = extrinsics[:3, :3] @ camera_direction
    world_direction /= np.linalg.norm(world_direction)
    return extrinsics[:3, 3].copy(), world_direction


def load_camera(manifest: dict) -> tuple[np.ndarray, np.ndarray]:
    root = Path(manifest["converted_root"])
    item = next(
        row
        for row in manifest["episodes"]
        if row["task"] == "reach_target" and int(row["variation"]) == 0
    )
    episode_dir = root / item["relative_path"]
    metadata_path = episode_dir / "metadata.json"
    if not metadata_path.exists():
        metadata_path = episode_dir / "meta.json"
    metadata = json.loads(metadata_path.read_text())
    with (Path(metadata["source_episode_dir"]) / "low_dim_obs.pkl").open("rb") as handle:
        observation = pickle.load(handle)[0]
    return (
        np.asarray(observation.misc["front_camera_intrinsics"], dtype=np.float64),
        np.asarray(observation.misc["front_camera_extrinsics"], dtype=np.float64),
    )


def load_state_labels(path: Path) -> dict[tuple[int, str], np.ndarray]:
    payload = json.loads(path.read_text())
    if payload.get("test_data_used") is not False:
        raise ValueError("state-label artifact must explicitly assert test_data_used=false")
    return {
        (int(row["episode_index"]), str(row["split"])): np.asarray(
            row["target_xyz"], dtype=np.float64
        )
        for row in payload["rows"]
    }


def load_rows(
    manifest: dict,
    state_labels: dict[tuple[int, str], np.ndarray],
    split: str,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
) -> dict[str, object]:
    root = Path(manifest["converted_root"])
    features, depths, targets, origins, directions, episodes = [], [], [], [], [], []
    for item in manifest["episodes"]:
        if (
            item["task"] != "reach_target"
            or int(item["variation"]) != 0
            or item["split"] != split
        ):
            continue
        episode_index = int(item["episode_index"])
        key = (episode_index, split)
        if key not in state_labels:
            continue
        path = root / item["relative_path"]
        image = np.asarray(Image.open(path / "head_images" / "000000.png").convert("RGB"))
        measurement = red_target_measurement(image)
        origin, direction = camera_ray(measurement, intrinsics, extrinsics)
        target = state_labels[key]
        features.append(depth_features(measurement))
        depths.append(float(np.dot(target - origin, direction)))
        targets.append(target)
        origins.append(origin)
        directions.append(direction)
        episodes.append(episode_index)
    if not features:
        raise RuntimeError(f"no reach_target/{split} rows with state labels in manifest")
    return {
        "features": np.stack(features),
        "depths": np.asarray(depths),
        "targets": np.stack(targets),
        "origins": np.stack(origins),
        "directions": np.stack(directions),
        "episodes": episodes,
    }


def predict(rows: dict[str, object], coefficients: np.ndarray) -> np.ndarray:
    depth = np.asarray(rows["features"]) @ coefficients
    return np.asarray(rows["origins"]) + depth[:, None] * np.asarray(rows["directions"])


def metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, object]:
    error = prediction - target
    distance = np.linalg.norm(error, axis=1)
    return {
        "samples": int(target.shape[0]),
        "axis_mae_m": np.abs(error).mean(axis=0).tolist(),
        "rmse_m": float(np.sqrt(np.square(error).mean())),
        "mean_distance_m": float(distance.mean()),
        "median_distance_m": float(np.median(distance)),
        "p95_distance_m": float(np.quantile(distance, 0.95)),
        "max_distance_m": float(distance.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1e-3)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    state_labels = load_state_labels(args.state_labels)
    intrinsics, extrinsics = load_camera(manifest)
    train = load_rows(manifest, state_labels, "train", intrinsics, extrinsics)
    validation = load_rows(manifest, state_labels, "val", intrinsics, extrinsics)
    train_x = np.asarray(train["features"])
    regularizer = np.eye(train_x.shape[1], dtype=np.float64) * args.ridge
    regularizer[0, 0] = 0.0
    coefficients = np.linalg.solve(
        train_x.T @ train_x + regularizer,
        train_x.T @ np.asarray(train["depths"]),
    )
    train_prediction = predict(train, coefficients)
    validation_prediction = predict(validation, coefficients)
    payload = {
        "schema": "sparseroute-wam.rlbench-reach-visual-calibration.v3",
        "source": "train_rgb_plus_privileged_training_labels_runtime_rgb_only",
        "task": "reach_target",
        "variation": 0,
        "detector": {
            "strict_red_min": 150.0,
            "strict_green_blue_max": 50.0,
            "strict_ratio_min": 1.5,
            "broad_red_min": 40.0,
            "broad_green_blue_max": 50.0,
            "broad_ratio_min": 1.2,
            "broad_ratio_offset": 5.0,
            "component_selection": "maximum_strict_core_overlap_8_connected",
        },
        "feature_order": [
            "bias", "inverse_sqrt_area", "log_area", "u", "v", "u2", "uv", "v2",
            "spread_x", "spread_y",
        ],
        "coefficients": coefficients.tolist(),
        "front_camera_intrinsics": intrinsics.tolist(),
        "front_camera_extrinsics": extrinsics.tolist(),
        "ridge": args.ridge,
        "train_episode_indices": train["episodes"],
        "validation_episode_indices": validation["episodes"],
        "train_metrics": metrics(train_prediction, np.asarray(train["targets"])),
        "validation_metrics": metrics(
            validation_prediction, np.asarray(validation["targets"])
        ),
        "runtime_inputs": ["front_rgb"],
        "validation_labels_used_for_model_selection_only": True,
        "test_data_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
