#!/usr/bin/env python3
"""Train-only frozen-feature study for absolute PutUmbrella release positions."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot/put_umbrella_in_umbrella_stand/variation0"
FEATURES = ROOT / "data/rlbench_mt15_feature_cache/put_umbrella_in_umbrella_stand/variation_0"


def ridge(train_x, train_y, test_x, alpha):
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-4] = 1.0
    a, b = (train_x - mean) / scale, (test_x - mean) / scale
    ym = train_y.mean(0)
    coef = a.T @ np.linalg.solve(a @ a.T + alpha * np.eye(len(a)), train_y - ym)
    return b @ coef + ym


x, y = [], []
for i in range(72):
    feature = np.asarray(np.load(FEATURES / f"episode_{i:03d}.npy"), np.float64)[0].reshape(-1)
    with np.load(DATA / f"episode{i}.npz") as episode:
        g = np.asarray(episode["gripper"])
        close = np.flatnonzero(g < 0.5)
        release = np.flatnonzero((np.arange(len(g)) > int(close[0])) & (g >= 0.5))
        index = int(release[0]) if release.size else len(g) - 1
        target = np.asarray(episode["ee_pose"][index, :3], np.float64)
    x.append(feature); y.append(target)
x, y = np.asarray(x), np.asarray(y)
print("constant_mean_mm", np.linalg.norm(y[64:] - y[:64].mean(0), axis=1).round(6).tolist())
for alpha in [0.1, 1, 3.1623, 10, 100, 1000, 10000]:
    pred = ridge(x[:64], y[:64], x[64:], alpha)
    err = np.linalg.norm(pred - y[64:], axis=1) * 1000
    print("ridge", alpha, "mean", round(float(err.mean()), 3), "max", round(float(err.max()), 3),
          "per", err.round(3).tolist(), "bias_mm", ((y[64:] - pred).mean(0) * 1000).round(3).tolist())
for k in [1, 2, 3, 4, 6, 8]:
    mean, scale = x[:64].mean(0), x[:64].std(0)
    scale[scale < 1e-4] = 1.0
    a, b = (x[:64] - mean) / scale, (x[64:] - mean) / scale
    d = ((b[:, None] - a[None]) ** 2).mean(-1)
    order = np.argsort(d, axis=1)[:, :k]
    w = 1 / np.maximum(np.take_along_axis(np.sqrt(d), order, axis=1), 1e-8)
    pred = (y[:64][order] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    err = np.linalg.norm(pred - y[64:], axis=1) * 1000
    print("knn", k, "mean", round(float(err.mean()), 3), "max", round(float(err.max()), 3), "per", err.round(3).tolist())
