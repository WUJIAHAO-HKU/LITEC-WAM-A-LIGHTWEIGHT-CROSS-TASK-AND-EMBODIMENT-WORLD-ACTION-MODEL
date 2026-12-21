from __future__ import annotations

from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    pointcloud_from_depth_and_camera_params,
    quaternion_rotation_matrix_xyzw,
    umbrella_stand_top_measurement,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper/data/rlbench_mt15_rgbd_pilot")
TASK = "put_umbrella_in_umbrella_stand"


def candidates(rgb: np.ndarray, points: np.ndarray, ee: np.ndarray) -> dict[str, np.ndarray]:
    rgb = np.asarray(rgb, np.float32)
    points = np.asarray(points, np.float32)
    grey = rgb.mean(axis=-1)
    chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
    finite = np.all(np.isfinite(points), axis=-1)
    delta = points - ee[:3]
    distance = np.linalg.norm(delta, axis=-1)
    base = (
        (grey >= 15.0) & (grey <= 105.0) & (chroma <= 35.0) & finite
        & (distance >= 0.055) & (distance <= 0.400)
        & (points[..., 2] <= ee[2] - 0.035)
        & (points[..., 2] >= ee[2] - 0.400)
    )
    values = points[base]
    distances = distance[base]
    if len(values) < 8:
        return {}
    output: dict[str, np.ndarray] = {}
    for name, selected in (
        ("near_centroid", distances <= 0.180),
        ("far_shell", distances >= 0.160),
        ("far20", distances >= np.percentile(distances, 80.0)),
        ("far10", distances >= np.percentile(distances, 90.0)),
        ("low20", values[:, 2] <= np.percentile(values[:, 2], 20.0)),
        ("low10", values[:, 2] <= np.percentile(values[:, 2], 10.0)),
    ):
        chosen = values[selected]
        if len(chosen) >= 5:
            output[name] = np.median(chosen, axis=0).astype(np.float32)
    return output


route = RLBenchTrajectoryRoute(ROOT, (TASK,))
offsets: dict[str, list[np.ndarray]] = {}
local_features: dict[int, dict[str, np.ndarray]] = {}
release_poses: dict[int, np.ndarray] = {}
for path in route._episode_paths(TASK):
    index = int(path.stem.rsplit("episode", 1)[-1])
    if index > 79:
        continue
    with np.load(path) as episode:
        needed = {
            "front_rgb", "front_depth", "front_extrinsics", "front_intrinsics",
            "wrist_rgb", "wrist_depth", "wrist_extrinsics", "wrist_intrinsics",
            "ee_pose", "gripper",
        }
        if not needed.issubset(episode.files):
            continue
        gripper = np.asarray(episode["gripper"], np.float32)
        release = np.flatnonzero((gripper[:-1] < 0.5) & (gripper[1:] >= 0.5))
        if not release.size:
            continue
        insertion = int(release[0])
        ee_poses = np.asarray(episode["ee_pose"], np.float32)
        initial_points = pointcloud_from_depth_and_camera_params(
            episode["front_depth"][0], episode["front_extrinsics"][0],
            episode["front_intrinsics"][0],
        )
        stand = umbrella_stand_top_measurement(episode["front_rgb"][0], initial_points)
        if stand is None:
            continue
        close = np.flatnonzero((gripper[:-1] >= 0.5) & (gripper[1:] < 0.5))
        start = int(close[0] + 1) if close.size else 0
        samples: dict[str, list[np.ndarray]] = {}
        for step in range(start, insertion + 1):
            ee = ee_poses[step]
            if gripper[step] >= 0.5 or ee[2] < ee_poses[insertion, 2] + 0.025:
                continue
            wrist_points = pointcloud_from_depth_and_camera_params(
                episode["wrist_depth"][step], episode["wrist_extrinsics"][step],
                episode["wrist_intrinsics"][step],
            )
            rotation = quaternion_rotation_matrix_xyzw(ee[3:7])
            for name, world in candidates(episode["wrist_rgb"][step], wrist_points, ee).items():
                local = rotation.T @ (world - ee[:3])
                if np.all(np.isfinite(local)):
                    samples.setdefault(name, []).append(local.astype(np.float32))
        release_rotation = quaternion_rotation_matrix_xyzw(ee_poses[insertion, 3:7])
        release_poses[index] = ee_poses[insertion].copy()
        for name, values in samples.items():
            if len(values) < 5:
                continue
            local = np.median(np.stack(values), axis=0)
            local_features.setdefault(index, {})[name] = local.astype(np.float32)
            projected = ee_poses[insertion, :3] + release_rotation @ local
            offsets.setdefault(name, []).append((projected - stand).astype(np.float32))

for name, rows in sorted(offsets.items()):
    values = np.stack(rows)
    median = np.median(values, axis=0)
    scale = 1.4826 * np.median(np.abs(values - median[None]), axis=0)
    print(name, "episodes", len(values), "offset", median.tolist(), "scale", scale.tolist())

queries = {
    730085: np.asarray([0.00204753, 0.01859892, 0.09067276, -0.00086722, -0.04293552, 0.30434877]),
    730086: np.asarray([0.00619510, 0.01507629, 0.08686203, -0.00982124, -0.02731623, 0.30656117]),
    730089: np.asarray([0.00083958, 0.01391032, 0.07801040, 0.01329969, -0.03347285, 0.30280125]),
}
indices = sorted(
    index for index, features in local_features.items()
    if "near_centroid" in features and "low10" in features
)
matrix = np.stack([
    np.concatenate([local_features[index]["near_centroid"], local_features[index]["low10"]])
    for index in indices
])
center = np.median(matrix, axis=0)
scale = np.maximum(1.4826 * np.median(np.abs(matrix - center[None]), axis=0), 0.005)
for seed, query in queries.items():
    distance = np.linalg.norm((matrix - query[None]) / scale[None], axis=1)
    order = np.argsort(distance)[:5]
    print("query", seed, "nearest", [
        {
            "episode": indices[int(i)],
            "distance": float(distance[int(i)]),
            "release_pose": release_poses[indices[int(i)]].tolist(),
        }
        for i in order
    ])
for index in (25, 56, 72):
    feature = local_features.get(index, {})
    print(
        "selected", index,
        "near", feature.get("near_centroid", np.full(3, np.nan)).tolist(),
        "distal", feature.get("low10", np.full(3, np.nan)).tolist(),
        "release_pose", release_poses.get(index, np.full(7, np.nan)).tolist(),
    )
