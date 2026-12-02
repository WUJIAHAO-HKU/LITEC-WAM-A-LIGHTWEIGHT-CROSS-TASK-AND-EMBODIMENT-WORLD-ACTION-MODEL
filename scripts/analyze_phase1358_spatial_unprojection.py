#!/usr/bin/env python3
"""Train-only audit of heatmap-to-point-cloud Plug residual geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sparseroute_wam.models.rlbench_trajectory_route import (
    PlugSpatialGeometry,
    quaternion_rotation_matrix_xyzw,
)


FRONT_CENTER = np.asarray([0.32, 0.0, 0.90], np.float32)
FRONT_SCALE = np.asarray([0.30, 0.30, 0.20], np.float32)


def expected_uv(logits: torch.Tensor) -> np.ndarray:
    probability = torch.softmax(logits, dim=2).reshape(-1, 2, 64, 64)
    axis = torch.arange(64, device=logits.device, dtype=logits.dtype)
    u = (probability.sum(2) * axis[None, None]).sum(2)
    v = (probability.sum(3) * axis[None, None]).sum(2)
    return torch.stack((u, v), dim=2)[0].cpu().numpy().astype(np.float32)


def view_tensor(
    rgb: np.ndarray, points: np.ndarray, pose: np.ndarray, wrist: bool
) -> np.ndarray:
    colour = np.asarray(rgb, np.float32) / 255.0
    cloud = np.asarray(points, np.float32)
    if wrist:
        rotation = quaternion_rotation_matrix_xyzw(pose[3:7])
        geometry = ((cloud - pose[:3]) @ rotation) / 0.25
    else:
        geometry = (cloud - FRONT_CENTER) / FRONT_SCALE
    value = np.concatenate((colour, geometry), axis=2).transpose(2, 0, 1)
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def nearest_uv(points: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    error = np.sum((np.asarray(points, np.float32) - xyz) ** 2, axis=2)
    error[~np.isfinite(error)] = np.inf
    index = int(np.argmin(error))
    v, u = np.unravel_index(index, error.shape)
    return np.asarray([u, v], np.float32)


def cloud_point(points: np.ndarray, uv: np.ndarray) -> np.ndarray:
    u = int(np.clip(np.rint(uv[0]), 0, 63))
    v = int(np.clip(np.rint(uv[1]), 0, 63))
    cloud = np.asarray(points, np.float32)
    candidates = cloud[max(0, v - 1):min(64, v + 2), max(0, u - 1):min(64, u + 2)]
    candidates = candidates.reshape(-1, 3)
    candidates = candidates[np.all(np.isfinite(candidates), axis=1)]
    if not len(candidates):
        return np.full(3, np.nan, np.float32)
    center = cloud[v, u]
    if np.all(np.isfinite(center)):
        return center
    return np.median(candidates, axis=0).astype(np.float32)


def stats(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, np.float32)
    return {
        "n": int(len(array)),
        "mean_mm": float(array.mean() * 1000.0),
        "median_mm": float(np.median(array) * 1000.0),
        "p90_mm": float(np.percentile(array, 90) * 1000.0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu")
    model = PlugSpatialGeometry().cuda().eval()
    model.load_state_dict(payload["state_dict"])
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    coords = np.stack((xx / 31.5 - 1.0, yy / 31.5 - 1.0)).astype(np.float32)
    errors = {key: [] for key in (
        "head", "front_unproject", "wrist_unproject", "fused_unproject",
        "front_oracle", "wrist_oracle", "fused_oracle",
    )}
    near_errors = {key: [] for key in errors}
    per_sample = []
    with torch.no_grad():
        for path in sorted(args.data_root.glob("shard_*/episode_*.npz")):
            with np.load(path, allow_pickle=False) as sample:
                if not bool(sample["exact_replay_success"]):
                    continue
                episode = int(sample["episode_index"])
                for index in range(len(sample["source_frame"])):
                    pose = np.asarray(sample["ee_pose"][index], np.float32)
                    front_cloud = np.asarray(sample["front_point_cloud"][index], np.float32)
                    wrist_cloud = np.asarray(sample["wrist_point_cloud"][index], np.float32)
                    front = np.concatenate((view_tensor(
                        sample["front_rgb"][index], front_cloud, pose, False
                    ), coords), axis=0)
                    wrist = np.concatenate((view_tensor(
                        sample["wrist_rgb"][index], wrist_cloud, pose, True
                    ), coords), axis=0)
                    state = np.concatenate(((pose[:3] - FRONT_CENTER) / FRONT_SCALE, pose[3:7]))
                    output, front_logits, wrist_logits = model(
                        torch.from_numpy(front[None]).cuda(),
                        torch.from_numpy(wrist[None]).cuda(),
                        torch.from_numpy(state.astype(np.float32)[None]).cuda(),
                    )
                    true = np.asarray(sample["center_residual"][index], np.float32)
                    head = output[0, :3].cpu().numpy() * float(payload["translation_scale"])
                    targets = np.stack((
                        np.asarray(sample["hole_positions"][index], np.float32).mean(0),
                        np.asarray(sample["prong_positions"][index], np.float32).mean(0),
                    ))
                    front_uv = expected_uv(front_logits)
                    wrist_uv = expected_uv(wrist_logits)
                    front_residual = cloud_point(front_cloud, front_uv[0]) - cloud_point(front_cloud, front_uv[1])
                    wrist_residual = cloud_point(wrist_cloud, wrist_uv[0]) - cloud_point(wrist_cloud, wrist_uv[1])
                    fused = np.nanmean(np.stack((front_residual, wrist_residual)), axis=0)
                    front_oracle_uv = np.stack([nearest_uv(front_cloud, xyz) for xyz in targets])
                    wrist_oracle_uv = np.stack([nearest_uv(wrist_cloud, xyz) for xyz in targets])
                    front_oracle = cloud_point(front_cloud, front_oracle_uv[0]) - cloud_point(front_cloud, front_oracle_uv[1])
                    wrist_oracle = cloud_point(wrist_cloud, wrist_oracle_uv[0]) - cloud_point(wrist_cloud, wrist_oracle_uv[1])
                    fused_oracle = np.nanmean(np.stack((front_oracle, wrist_oracle)), axis=0)
                    predictions = {
                        "head": head,
                        "front_unproject": front_residual,
                        "wrist_unproject": wrist_residual,
                        "fused_unproject": fused,
                        "front_oracle": front_oracle,
                        "wrist_oracle": wrist_oracle,
                        "fused_oracle": fused_oracle,
                    }
                    frame_to_release = int(sample["frames_to_release"][index])
                    row = {
                        "episode": episode,
                        "frames_to_release": frame_to_release,
                        "true": true.tolist(),
                    }
                    for key, prediction in predictions.items():
                        error = float(np.linalg.norm(prediction - true))
                        errors[key].append(error)
                        if frame_to_release <= 8:
                            near_errors[key].append(error)
                        row[key] = np.asarray(prediction).tolist()
                    per_sample.append(row)
    summary = {
        "all": {key: stats(value) for key, value in errors.items()},
        "near_release": {key: stats(value) for key, value in near_errors.items()},
        "samples": len(per_sample),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "samples.json").write_text(json.dumps(per_sample), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
