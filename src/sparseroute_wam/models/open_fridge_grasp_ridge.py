"""Compact train-only RGB-D object-frame predictor for OpenFridge."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _masked_statistics(points: np.ndarray, mask: np.ndarray) -> list[float]:
    values = points[mask]
    if len(values) < 8:
        return [0.0] * 25
    quantiles = np.quantile(values, (0.05, 0.25, 0.50, 0.75, 0.95), axis=0)
    covariance = np.cov(values[:, :2].T)
    return [
        float(len(values) / mask.size),
        *values.mean(axis=0).tolist(),
        *values.std(axis=0).tolist(),
        *quantiles.T.reshape(-1).tolist(),
        float(np.linalg.det(covariance)),
        float(np.trace(covariance)),
        float(np.ptp(values[:, 0])),
    ]


def open_fridge_object_frame_features(
    rgb: np.ndarray, points: np.ndarray, grid: int
) -> np.ndarray:
    """Summarize fridge geometry without simulator state or object masks."""
    rgb = np.asarray(rgb, np.float32)
    points = np.asarray(points, np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or points.shape != rgb.shape:
        raise ValueError("OpenFridge object frame requires matching HxWx3 RGB-D")
    grid = int(grid)
    if grid < 1:
        raise ValueError("OpenFridge object-frame grid must be positive")
    finite = np.all(np.isfinite(points), axis=-1)
    workspace = (
        finite
        & (points[..., 0] > 0.05) & (points[..., 0] < 0.70)
        & (points[..., 1] > -0.40) & (points[..., 1] < 0.65)
        & (points[..., 2] > 1.10) & (points[..., 2] < 1.42)
    )
    grey = rgb.mean(axis=-1)
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    masks = [workspace]
    for lower, upper in ((15, 60), (35, 100), (60, 130), (90, 180), (130, 240)):
        for maximum_chroma in (12, 30, 60):
            masks.append(
                workspace
                & (grey >= lower) & (grey <= upper)
                & (chroma <= maximum_chroma)
            )
    values: list[float] = []
    for mask in masks:
        values.extend(_masked_statistics(points, mask))
    height, width = workspace.shape
    for row in range(grid):
        y0, y1 = row * height // grid, (row + 1) * height // grid
        for column in range(grid):
            x0, x1 = column * width // grid, (column + 1) * width // grid
            local_mask = workspace[y0:y1, x0:x1]
            local_points = points[y0:y1, x0:x1][local_mask]
            local_rgb = rgb[y0:y1, x0:x1][local_mask]
            if len(local_points) < 3:
                values.extend([0.0] * 9)
            else:
                values.extend([
                    float(len(local_points) / local_mask.size),
                    *np.median(local_points, axis=0).tolist(),
                    *local_points.std(axis=0).tolist(),
                    float(local_rgb.mean() / 255.0),
                    float(
                        (local_rgb.max(axis=-1) - local_rgb.min(axis=-1)).mean()
                        / 255.0
                    ),
                ])
    return np.asarray(values, np.float32)


class OpenFridgeGraspRidge:
    """Frozen, sub-megabyte embodiment adapter selected without val/test."""

    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as artifact:
            if str(np.asarray(artifact["schema"]).item()) != (
                "sparseroute-wam.rlbench-open-fridge-grasp-ridge.v1"
            ):
                raise ValueError("unsupported OpenFridge grasp ridge artifact")
            if bool(np.asarray(artifact["official_validation_used"]).item()):
                raise ValueError("OpenFridge grasp ridge must not use validation")
            if bool(np.asarray(artifact["sealed_test_used"]).item()):
                raise ValueError("OpenFridge grasp ridge must not use sealed test")
            self.grid = int(np.asarray(artifact["grid"]).item())
            self.fusion = float(np.asarray(artifact["route_fusion"]).item())
            self.mean = np.asarray(artifact["feature_mean"], np.float32)
            self.scale = np.asarray(artifact["feature_scale"], np.float32)
            self.coefficient = np.asarray(artifact["coefficient"], np.float32)
            self.target_mean = np.asarray(artifact["target_mean"], np.float32)

    def predict(self, rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
        feature = open_fridge_object_frame_features(rgb, points, self.grid)
        if feature.shape != self.mean.shape:
            raise ValueError("OpenFridge object-frame feature width mismatch")
        return (
            (feature - self.mean) / self.scale @ self.coefficient + self.target_mean
        ).astype(np.float32)
