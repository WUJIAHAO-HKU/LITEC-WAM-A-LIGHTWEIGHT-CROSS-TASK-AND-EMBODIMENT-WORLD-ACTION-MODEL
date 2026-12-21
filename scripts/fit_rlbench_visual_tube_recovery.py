#!/usr/bin/env python3
"""Fit a compact train-only visual/proprioceptive recovery tube for EI-WAM.

The artifact never reads validation or sealed-test rollouts.  Visual weights
are selected with leave-one-train-episode-out target-pose retrieval, so the
deployment route is fixed before development evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DEFAULT_TASKS = (
    "close_box",
    "close_microwave",
    "toilet_seat_down",
    "slide_cabinet_open",
    "close_fridge",
    "open_box",
    "open_microwave",
    "toilet_seat_up",
    "open_fridge",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def quaternion_angles(quaternions: np.ndarray, reference: np.ndarray) -> np.ndarray:
    reference = reference / max(float(np.linalg.norm(reference)), 1e-8)
    dots = np.abs(np.asarray(quaternions, dtype=np.float32) @ reference)
    return 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))


def fit_task(
    task: str,
    episodes: list[dict],
    converted_root: Path,
    feature_cache_root: Path,
    bins_per_episode: int,
    lookahead: int,
    min_motion_m: float,
    max_train_episode_index: int | None,
) -> dict[str, np.ndarray]:
    records: dict[str, list[np.ndarray | float | int]] = {
        "ee_xyz": [],
        "ee_quat": [],
        "gripper": [],
        "target_xyz": [],
        "target_quat": [],
        "target_gripper": [],
        "progress": [],
        "target_progress": [],
        "visual": [],
        "episode_id": [],
    }
    train_episodes = sorted(
        (
            episode
            for episode in episodes
            if episode.get("split") == "train"
            and (
                max_train_episode_index is None
                or int(episode["episode_index"]) <= max_train_episode_index
            )
        ),
        key=lambda item: int(item["episode_index"]),
    )
    for episode in train_episodes:
        converted = converted_root / episode["relative_path"]
        variation = int(episode["variation"])
        episode_index = int(episode["episode_index"])
        feature_path = (
            feature_cache_root
            / task
            / f"variation_{variation}"
            / f"episode_{episode_index:03d}.npy"
        )
        if not feature_path.exists():
            raise FileNotFoundError(feature_path)
        ee_pose = np.load(converted / "ee_pose.npy", mmap_mode="r")
        qpos = np.load(converted / "qpos.npy", mmap_mode="r")
        features = np.load(feature_path, mmap_mode="r")
        length = min(len(ee_pose), len(qpos), len(features))
        if length < 2 or features.ndim != 3 or features.shape[1] != 2:
            continue
        indices = np.unique(
            np.linspace(0, max(0, length - 2), bins_per_episode).round().astype(int)
        )
        for index in indices:
            future = min(int(index) + lookahead, length - 1)
            delta = np.asarray(ee_pose[future, :3] - ee_pose[index, :3], dtype=np.float32)
            if float(np.linalg.norm(delta)) < min_motion_m:
                continue
            current_quat = np.array(
                ee_pose[index, 3:7], dtype=np.float32, copy=True
            )
            current_quat /= max(float(np.linalg.norm(current_quat)), 1e-8)
            future_quat = np.array(
                ee_pose[future, 3:7], dtype=np.float32, copy=True
            )
            future_quat /= max(float(np.linalg.norm(future_quat)), 1e-8)
            visual = np.asarray(features[index], dtype=np.float32).mean(axis=0)
            visual /= max(float(np.linalg.norm(visual)), 1e-8)
            records["ee_xyz"].append(np.asarray(ee_pose[index, :3], dtype=np.float32))
            records["ee_quat"].append(current_quat)
            records["gripper"].append(float(qpos[index, -1] >= 0.5))
            records["target_xyz"].append(np.asarray(ee_pose[future, :3], dtype=np.float32))
            records["target_quat"].append(future_quat)
            records["target_gripper"].append(float(qpos[future, -1] >= 0.5))
            records["progress"].append(float(index / max(length - 1, 1)))
            records["target_progress"].append(float(future / max(length - 1, 1)))
            records["visual"].append(visual)
            records["episode_id"].append(episode_index)
    if not records["ee_xyz"]:
        raise RuntimeError(f"no moving train prototypes were fitted for {task}")
    arrays = {
        key: np.asarray(values, dtype=np.int32 if key == "episode_id" else np.float32)
        for key, values in records.items()
    }
    arrays["visual"] = arrays["visual"].astype(np.float16)
    return arrays


def leave_one_episode_out_proxy(
    arrays: dict[str, np.ndarray],
    visual_weights: list[float],
    orientation_weight: float,
    pose_candidates: int,
    neighbors: int,
    query_limit: int,
) -> dict:
    count = len(arrays["ee_xyz"])
    query_indices = np.unique(
        np.linspace(0, count - 1, min(query_limit, count)).round().astype(int)
    )
    visuals = normalized_rows(arrays["visual"])
    errors = {float(weight): [] for weight in visual_weights}
    evaluated = 0
    for query in query_indices:
        mask = arrays["episode_id"] != arrays["episode_id"][query]
        mask &= np.abs(arrays["gripper"] - arrays["gripper"][query]) < 0.5
        mask &= arrays["progress"] >= arrays["progress"][query] - 0.02
        candidates = np.flatnonzero(mask)
        if candidates.size == 0:
            continue
        position = np.linalg.norm(
            arrays["ee_xyz"][candidates] - arrays["ee_xyz"][query], axis=1
        )
        angle = quaternion_angles(
            arrays["ee_quat"][candidates], arrays["ee_quat"][query]
        )
        pose = np.sqrt(np.square(position) + np.square(orientation_weight * angle))
        order = np.argsort(pose)[: max(1, min(pose_candidates, len(pose)))]
        local = candidates[order]
        visual_distance = np.clip(1.0 - visuals[local] @ visuals[query], 0.0, 2.0)
        for weight in visual_weights:
            combined = np.sqrt(
                np.square(pose[order]) + np.square(weight * np.sqrt(visual_distance))
            )
            selected_order = np.argsort(combined)[: max(1, min(neighbors, len(combined)))]
            selected = local[selected_order]
            scale = max(float(np.median(combined[selected_order])), 1e-3)
            blend = np.exp(-np.square(combined[selected_order] / scale))
            blend /= max(float(blend.sum()), 1e-8)
            prediction = np.sum(arrays["target_xyz"][selected] * blend[:, None], axis=0)
            errors[float(weight)].append(
                float(np.linalg.norm(prediction - arrays["target_xyz"][query]))
            )
        evaluated += 1
    summary = {
        str(weight): {
            "mean_target_xyz_error_m": float(np.mean(values)),
            "median_target_xyz_error_m": float(np.median(values)),
        }
        for weight, values in errors.items()
        if values
    }
    if not summary:
        raise RuntimeError("leave-one-episode-out visual proxy produced no queries")
    selected = min(
        summary,
        key=lambda key: (
            summary[key]["mean_target_xyz_error_m"],
            summary[key]["median_target_xyz_error_m"],
            float(key),
        ),
    )
    return {
        "query_count": evaluated,
        "candidate_weights_m": visual_weights,
        "metrics": summary,
        "selected_visual_weight_m": float(selected),
        "selection_rule": "minimum mean target_xyz error, then median, then smaller weight",
        "proxy_is_success_rate": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tasks", nargs="*", default=list(DEFAULT_TASKS))
    parser.add_argument("--bins-per-episode", type=int, default=32)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--min-motion-m", type=float, default=5e-4)
    parser.add_argument("--visual-weights", nargs="+", type=float, default=[0.0, 0.01, 0.02, 0.04, 0.08])
    parser.add_argument("--orientation-weight", type=float, default=0.04)
    parser.add_argument("--pose-candidates", type=int, default=256)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--diagnostic-query-limit", type=int, default=256)
    parser.add_argument(
        "--max-train-episode-index",
        type=int,
        default=None,
        help=(
            "optional nested-training boundary; episodes above this index are "
            "excluded even when the source manifest labels them train"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_train_episode_index is not None and args.max_train_episode_index < 0:
        raise ValueError("maximum train episode index cannot be negative")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("expected a formal EI-WAM RLBench manifest")
    if not manifest.get("collection_complete"):
        raise ValueError("visual recovery requires the complete formal train collection")
    unknown = set(args.tasks) - set(manifest["tasks"])
    if unknown:
        raise ValueError(f"tasks are absent from manifest: {sorted(unknown)}")
    converted_root = Path(manifest["converted_root"])
    grouped = {task: [] for task in args.tasks}
    for episode in manifest["episodes"]:
        if episode["task"] in grouped:
            grouped[episode["task"]].append(episode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    task_records = {}
    prototype_count = 0
    for task in args.tasks:
        arrays = fit_task(
            task,
            grouped[task],
            converted_root,
            args.feature_cache_root,
            args.bins_per_episode,
            args.lookahead,
            args.min_motion_m,
            args.max_train_episode_index,
        )
        proxy = leave_one_episode_out_proxy(
            arrays,
            args.visual_weights,
            args.orientation_weight,
            args.pose_candidates,
            args.neighbors,
            args.diagnostic_query_limit,
        )
        payload_name = f"{task}.npz"
        payload_path = args.output_dir / payload_name
        np.savez_compressed(payload_path, **arrays)
        prototype_count += len(arrays["ee_xyz"])
        task_records[task] = {
            "payload": payload_name,
            "payload_sha256": sha256(payload_path),
            "prototype_count": len(arrays["ee_xyz"]),
            "train_episode_count": int(len(np.unique(arrays["episode_id"]))),
            "maximum_train_episode_index": args.max_train_episode_index,
            "visual_dim": int(arrays["visual"].shape[1]),
            "leave_one_train_episode_out_proxy": proxy,
        }
        print(
            f"[visual-tube] {task}: prototypes={len(arrays['ee_xyz'])} "
            f"weight={proxy['selected_visual_weight_m']:.3f}",
            flush=True,
        )
    artifact = {
        "schema": "sparseroute-wam.rlbench-visual-tube-recovery.v1",
        "protocol": manifest["protocol"],
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "formal_manifest": str(args.manifest.resolve()),
        "formal_manifest_sha256": sha256(args.manifest),
        "feature_cache_root": str(args.feature_cache_root.resolve()),
        "fit_config": {
            "bins_per_episode": args.bins_per_episode,
            "lookahead_frames": args.lookahead,
            "min_motion_m": args.min_motion_m,
            "orientation_weight_m_per_rad": args.orientation_weight,
            "pose_candidates": args.pose_candidates,
            "neighbors": args.neighbors,
            "maximum_train_episode_index": args.max_train_episode_index,
        },
        "prototype_count": prototype_count,
        "tasks": task_records,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(artifact, indent=2))
    print(
        f"[visual-tube] wrote {manifest_path} with {len(task_records)} tasks "
        f"and {prototype_count} train-only prototypes",
        flush=True,
    )


if __name__ == "__main__":
    main()
