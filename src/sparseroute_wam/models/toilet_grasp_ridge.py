"""Tiny train-only RGB-D/RGB ridge predictor for task contact alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def toilet_grasp_features(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    rgbf = np.asarray(rgb, np.float32) / 255.0
    points = np.asarray(points, np.float32)
    if rgbf.ndim != 3 or rgbf.shape[-1] != 3 or points.shape != rgbf.shape:
        raise ValueError("contact predictor requires matching HxWx3 RGB and points")
    features: list[float] = []
    maximum = rgbf.max(axis=-1)
    saturation = maximum - rgbf.min(axis=-1)
    finite = np.all(np.isfinite(points), axis=-1)
    workspace = (
        finite
        & (points[..., 2] > 0.90) & (points[..., 2] < 1.06)
        & (points[..., 0] > -0.20) & (points[..., 0] < 0.40)
        & (points[..., 1] > -0.50) & (points[..., 1] < 0.20)
        & (maximum > 0.18)
    )
    for threshold in (0.08, 0.16, 0.28):
        values = points[workspace & (saturation < threshold)]
        if len(values) < 5:
            features.extend([0.0] * 27)
        else:
            features.extend(
                np.quantile(values, (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95), axis=0)
                .T.reshape(-1).tolist()
            )
            features.extend(values.mean(axis=0).tolist())
            features.extend(values.std(axis=0).tolist())
    coarse = points[::4, ::4].copy()
    coarse_finite = np.all(np.isfinite(coarse), axis=-1)
    coarse[~coarse_finite] = 0.0
    coarse[..., 0] /= 0.5
    coarse[..., 1] /= 0.5
    coarse[..., 2] = (coarse[..., 2] - 1.0) / 0.5
    features.extend(coarse.reshape(-1).tolist())
    features.extend(rgbf[::4, ::4].reshape(-1).tolist())
    features.extend(coarse_finite.reshape(-1).astype(np.float32).tolist())
    return np.asarray(features, np.float32)


class ToiletGraspRidge:
    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as artifact:
            schema = str(np.asarray(artifact["schema"]).item())
            if schema != "sparseroute-wam.rlbench-toilet-grasp-ridge.v1":
                raise ValueError("unsupported toilet grasp ridge artifact")
            if bool(np.asarray(artifact["official_validation_used"]).item()):
                raise ValueError("toilet grasp ridge must not use official validation")
            if bool(np.asarray(artifact["sealed_test_used"]).item()):
                raise ValueError("toilet grasp ridge must not use sealed test")
            self.mean = np.asarray(artifact["feature_mean"], np.float32)
            self.scale = np.asarray(artifact["feature_scale"], np.float32)
            self.coefficient = np.asarray(artifact["coefficient"], np.float32)
            self.target_mean = np.asarray(artifact["target_mean"], np.float32)
            self.orientation_mean = None
            self.orientation_scale = None
            self.orientation_coefficient = None
            self.orientation_target_mean = None
            self.orientation_blend = 0.0
            self.position_bias_xy = np.zeros(2, np.float32)
            self.rgb_only = bool(np.asarray(artifact["rgb_only"]).item()) if "rgb_only" in artifact.files else False
            if "position_bias_xy" in artifact.files:
                self.position_bias_xy = np.asarray(
                    artifact["position_bias_xy"], np.float32
                ).reshape(2)
            if "orientation_coefficient" in artifact.files:
                self.orientation_mean = np.asarray(
                    artifact["orientation_feature_mean"], np.float32
                )
                self.orientation_scale = np.asarray(
                    artifact["orientation_feature_scale"], np.float32
                )
                self.orientation_coefficient = np.asarray(
                    artifact["orientation_coefficient"], np.float32
                )
                self.orientation_target_mean = np.asarray(
                    artifact["orientation_target_mean"], np.float32
                )
                self.orientation_blend = float(
                    np.asarray(artifact["orientation_blend"]).item()
                )

    def predict(self, rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
        if self.rgb_only:
            points = np.zeros_like(np.asarray(rgb), dtype=np.float32)
        feature = toilet_grasp_features(rgb, points)
        if feature.shape != self.mean.shape:
            raise ValueError("toilet grasp feature width does not match artifact")
        return (((feature - self.mean) / self.scale) @ self.coefficient + self.target_mean).astype(np.float32)

    def predict_orientation(
        self, rgb: np.ndarray, points: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        if self.orientation_coefficient is None:
            return None
        if self.rgb_only:
            points = np.zeros_like(np.asarray(rgb), dtype=np.float32)
        feature = toilet_grasp_features(rgb, points)
        if feature.shape != self.orientation_mean.shape:
            raise ValueError("toilet orientation feature width does not match artifact")
        quaternion = (
            (feature - self.orientation_mean)
            / self.orientation_scale
            @ self.orientation_coefficient
            + self.orientation_target_mean
        ).astype(np.float32)
        norm = float(np.linalg.norm(quaternion))
        if not np.isfinite(norm) or norm < 1e-8:
            return None
        return quaternion / norm, self.orientation_blend
