#!/usr/bin/env python3
from pathlib import Path

import cv2
import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    pointcloud_from_depth_and_camera_params,
)


ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/data/rlbench_mt15_rgbd_pilot/"
    "plug_charger_in_power_supply/variation0"
)

correct_area, largest_area, correct_dist, largest_dist = [], [], [], []
for index in range(90):
    with np.load(ROOT / f"episode{index}.npz") as episode:
        rgb = np.asarray(episode["wrist_rgb"][0], np.uint8)
        points = pointcloud_from_depth_and_camera_params(
            episode["wrist_depth"][0],
            episode["wrist_extrinsics"][0],
            episode["wrist_intrinsics"][0],
        )
        gripper = np.asarray(episode["gripper"], np.float32)
        close = np.flatnonzero(gripper < 0.5)
        grasp = np.asarray(episode["ee_pose"][int(close[0]), :3], np.float32)
    mask = (
        (rgb.max(axis=-1) < 75)
        & np.all(np.isfinite(points), axis=-1)
        & (points[..., 2] >= 0.70)
        & (points[..., 2] <= 0.90)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    rows = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if not 3 <= area <= 300:
            continue
        selected = labels == label
        center = np.median(points[selected], axis=0)
        distance = float(np.linalg.norm(center[:2] - grasp[:2]))
        mean_rgb = rgb[selected].mean(axis=0)
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        rows.append((distance, area, center, mean_rgb, w, h))
    if not rows:
        print(index, "NONE")
        continue
    correct = min(rows, key=lambda row: row[0])
    largest = max(rows, key=lambda row: row[1])
    correct_dist.append(correct[0]); correct_area.append(correct[1])
    largest_dist.append(largest[0]); largest_area.append(largest[1])
    print(
        index,
        "correct", correct[1], round(correct[0] * 1000, 1),
        np.round(correct[2], 3).tolist(), np.round(correct[3], 1).tolist(),
        (correct[4], correct[5]),
        "largest", largest[1], round(largest[0] * 1000, 1),
    )

print("correct_area", min(correct_area), np.median(correct_area), max(correct_area))
print("largest_area", min(largest_area), np.median(largest_area), max(largest_area))
print("correct_dist_mm", np.percentile(np.asarray(correct_dist) * 1000, [0, 50, 90, 100]).tolist())
print("largest_dist_mm", np.percentile(np.asarray(largest_dist) * 1000, [0, 50, 90, 100]).tolist())
