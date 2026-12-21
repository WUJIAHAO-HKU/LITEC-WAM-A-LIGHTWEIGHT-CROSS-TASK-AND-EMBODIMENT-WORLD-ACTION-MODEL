#!/usr/bin/env python3
"""Train-only study of PutUmbrella grasp-to-release transform prediction."""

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


x, transform = [], []
for i in range(72):
    x.append(np.asarray(np.load(FEATURES / f"episode_{i:03d}.npy"), np.float64)[0].reshape(-1))
    with np.load(DATA / f"episode{i}.npz") as episode:
        g = np.asarray(episode["gripper"])
        close = int(np.flatnonzero(g < 0.5)[0])
        opened = np.flatnonzero((np.arange(len(g)) > close) & (g >= 0.5))
        release = int(opened[0]) if opened.size else len(g) - 1
        transform.append(np.asarray(episode["ee_pose"][release, :3] - episode["ee_pose"][close, :3], np.float64))
x, transform = np.asarray(x), np.asarray(transform)
unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
distance = 1.0 - unit[64:] @ unit[:64].T
nearest = np.argmin(distance, axis=1)
base = transform[nearest]
base_err = np.linalg.norm(base - transform[64:], axis=1) * 1000
print("nearest", nearest.tolist(), "mean", round(float(base_err.mean()), 3), "max", round(float(base_err.max()), 3), "per", base_err.round(3).tolist())
for alpha in [0.1, 1, 3.1623, 10, 100, 1000, 10000, 100000]:
    pred = ridge(x[:64], transform[:64], x[64:], alpha)
    err = np.linalg.norm(pred - transform[64:], axis=1) * 1000
    print("ridge", alpha, "mean", round(float(err.mean()), 3), "max", round(float(err.max()), 3), "per", err.round(3).tolist())
for k in [1, 2, 3, 4, 6, 8]:
    order = np.argsort(distance, axis=1)[:, :k]
    w = 1 / np.maximum(np.take_along_axis(np.sqrt(np.maximum(distance, 0)), order, axis=1), 1e-8)
    pred = (transform[:64][order] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    err = np.linalg.norm(pred - transform[64:], axis=1) * 1000
    print("cos_knn", k, "mean", round(float(err.mean()), 3), "max", round(float(err.max()), 3), "per", err.round(3).tolist())
