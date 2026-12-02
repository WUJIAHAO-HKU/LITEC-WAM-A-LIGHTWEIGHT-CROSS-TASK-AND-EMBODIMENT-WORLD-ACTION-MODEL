"""Tiny train-only RGB-D contact predictor for CloseMicrowave route alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def close_microwave_contact_features(rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Encode the initial front RGB-D observation without simulator state."""
    rgbf = np.asarray(rgb, np.float32) / 255.0
    points = np.asarray(points, np.float32)
    if rgbf.ndim != 3 or rgbf.shape[-1] != 3 or points.shape != rgbf.shape:
        raise ValueError("close-microwave predictor requires matching HxWx3 RGB and points")

    finite = np.all(np.isfinite(points), axis=-1)
    maximum = rgbf.max(axis=-1)
    minimum = rgbf.min(axis=-1)
    saturation = maximum - minimum
    workspace = (
        finite
        & (points[..., 2] > 0.82) & (points[..., 2] < 1.38)
        & (points[..., 0] > -0.30) & (points[..., 0] < 0.70)
        & (points[..., 1] > -0.45) & (points[..., 1] < 0.50)
    )

    features: list[float] = []
    masks = (
        workspace,
        workspace & (saturation < 0.08) & (maximum > 0.12),
        workspace & (maximum < 0.42),
        workspace & (maximum > 0.42),
    )
    for mask in masks:
        values = points[mask]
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
    coarse[..., 0] /= 0.7
    coarse[..., 1] /= 0.7
    coarse[..., 2] = (coarse[..., 2] - 1.0) / 0.7
    features.extend(coarse.reshape(-1).tolist())
    features.extend(rgbf[::4, ::4].reshape(-1).tolist())
    features.extend(coarse_finite.reshape(-1).astype(np.float32).tolist())
    return np.asarray(features, np.float32)


class CloseMicrowaveContactRidge:
    def __init__(self, path: Path | str) -> None:
        with np.load(Path(path), allow_pickle=False) as artifact:
            schema = str(np.asarray(artifact["schema"]).item())
            if schema != "sparseroute-wam.rlbench-close-microwave-contact-ridge.v1":
                raise ValueError("unsupported close-microwave contact ridge artifact")
            if bool(np.asarray(artifact["official_validation_used"]).item()):
                raise ValueError("close-microwave contact ridge must not use official validation")
            if bool(np.asarray(artifact["sealed_test_used"]).item()):
                raise ValueError("close-microwave contact ridge must not use sealed test")
            self.mean = np.asarray(artifact["feature_mean"], np.float32)
            self.scale = np.asarray(artifact["feature_scale"], np.float32)
            self.coefficient = np.asarray(artifact["coefficient"], np.float32)
            self.target_mean = np.asarray(artifact["target_mean"], np.float32)

    def predict(self, rgb: np.ndarray, points: np.ndarray) -> np.ndarray:
        feature = close_microwave_contact_features(rgb, points)
        if feature.shape != self.mean.shape:
            raise ValueError("close-microwave contact feature width does not match artifact")
        return (((feature - self.mean) / self.scale) @ self.coefficient + self.target_mean).astype(np.float32)
