#!/usr/bin/env python3
"""Build the episode-disjoint RLBench EI-WAM training manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from sparseroute_wam.data.rlbench_eiwam import RLBenchNormalizer


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_torch(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-manifest", type=Path, required=True)
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-episodes-per-task", type=int, default=90)
    parser.add_argument("--total-episodes-per-task", type=int, default=100)
    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--episode-allowlist-manifest", type=Path, default=None)
    parser.add_argument(
        "--state-representation",
        choices=["joint_gripper", "ee_pose_gripper"],
        default="joint_gripper",
    )
    parser.add_argument("--persistent-initial-frame", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol = json.loads(args.protocol_manifest.read_text())
    if protocol.get("protocol") != "mt15_v1" or len(protocol.get("tasks", [])) != 15:
        raise ValueError("expected the frozen RLBench MT15_V1 protocol manifest")
    tasks = [str(item["task"]) for item in protocol["tasks"]]
    task_variations = {str(item["task"]): int(item["variation"]) for item in protocol["tasks"]}
    checkpoint = load_torch(args.base_checkpoint)
    config = checkpoint["model_config"]
    root = args.converted_root.resolve()
    allowed_relative_paths = None
    if args.episode_allowlist_manifest is not None:
        reference = json.loads(args.episode_allowlist_manifest.read_text())
        allowed_relative_paths = {str(item["relative_path"]) for item in reference["episodes"]}
    episodes = []
    task_counts = {task: 0 for task in tasks}
    seen_task_episodes = set()
    action_sum = np.zeros(7, dtype=np.float64)
    action_square = np.zeros(7, dtype=np.float64)
    state_sum = np.zeros(8, dtype=np.float64)
    state_square = np.zeros(8, dtype=np.float64)
    train_frames = 0
    gripper_open = 0.0
    train_actions = []
    train_positions = []
    task_train_positions = {task: [] for task in tasks}
    for path in sorted(p for p in root.glob("*") if p.is_dir()):
        if allowed_relative_paths is not None and str(path.relative_to(root)) not in allowed_relative_paths:
            continue
        metadata_path = path / "metadata.json"
        if not metadata_path.exists():
            continue
        metadata = json.loads(metadata_path.read_text())
        task = str(metadata.get("task_name", ""))
        if task not in task_counts:
            continue
        if int(metadata.get("variation", -1)) != task_variations[task]:
            continue
        match = re.fullmatch(r"episode(\d+)", str(metadata.get("native_episode", "")))
        if match is None:
            raise ValueError(f"missing native episode index: {path}")
        episode_index = int(match.group(1))
        episode_key = (task, episode_index)
        if episode_key in seen_task_episodes:
            raise ValueError(f"duplicate task/episode in locked variation: {episode_key}")
        seen_task_episodes.add(episode_key)
        # The converted root may contain additional episodes reserved for
        # later protocol stages.  `total_episodes_per_task` defines the prefix
        # admitted to this manifest, so ignore data outside that prefix.
        if not 0 <= episode_index < args.total_episodes_per_task:
            continue
        if metadata.get("action_representation") != "eiwam_latent7":
            raise ValueError(f"non-latent RLBench action data: {path}")
        if bool(metadata.get("smoke_test_representative")):
            raise ValueError(f"smoke representative cannot enter training: {path}")
        actions = np.load(path / "actions.npy")
        joints = np.load(path / "qpos.npy")
        ee_pose = np.load(path / "ee_pose.npy")
        frames = int(metadata["frames"])
        if actions.shape != (frames, 7) or joints.shape != (frames, 8) or ee_pose.shape != (frames, 7):
            raise ValueError(f"shape mismatch: {path}")
        states = (
            joints
            if args.state_representation == "joint_gripper"
            else np.concatenate((ee_pose, joints[:, 7:8]), axis=1)
        )
        split = "train" if episode_index < args.train_episodes_per_task else "val"
        episodes.append({
            "task": task,
            "variation": task_variations[task],
            "episode_index": episode_index,
            "frames": frames,
            "split": split,
            "relative_path": str(path.relative_to(root)),
            "seed": 730000 + episode_index,
        })
        task_counts[task] += 1
        if split == "train":
            action_sum += actions.sum(axis=0)
            action_square += np.square(actions).sum(axis=0)
            state_sum += states.sum(axis=0)
            state_square += np.square(states).sum(axis=0)
            train_frames += frames
            gripper_open += float(actions[:, 6].sum())
            train_actions.append(actions[:, :6])
            train_positions.append(ee_pose[:, :3])
            task_train_positions[task].append(ee_pose[:, :3])
    if train_frames == 0:
        raise ValueError("no formal RLBench training frames found")
    complete = all(count == args.total_episodes_per_task for count in task_counts.values())
    if not complete and not args.allow_incomplete:
        raise ValueError(f"incomplete MT15 collection: {task_counts}")
    action_mean = action_sum / train_frames
    action_std = np.sqrt(np.maximum(action_square / train_frames - action_mean**2, 1e-8))
    state_mean = state_sum / train_frames
    state_std = np.sqrt(np.maximum(state_square / train_frames - state_mean**2, 1e-8))
    action_mean[6] = 0.0
    action_std[6] = 1.0
    normalizer = RLBenchNormalizer(
        tuple(action_mean.tolist()), tuple(action_std.tolist()),
        tuple(state_mean.tolist()), tuple(state_std.tolist()),
    )
    continuous_actions = np.concatenate(train_actions, axis=0)
    all_positions = np.concatenate(train_positions, axis=0)
    translation_abs_limit = np.quantile(np.abs(continuous_actions[:, :3]), 0.999, axis=0)
    rotation_norm_limit = float(np.quantile(np.linalg.norm(continuous_actions[:, 3:6], axis=1), 0.999))
    workspace_margin = 0.02
    global_lower = np.quantile(all_positions, 0.001, axis=0) - workspace_margin
    global_upper = np.quantile(all_positions, 0.999, axis=0) + workspace_margin
    task_workspace = {}
    for task in tasks:
        task_positions = task_train_positions[task]
        if task_positions:
            values = np.concatenate(task_positions, axis=0)
            lower = np.quantile(values, 0.001, axis=0) - workspace_margin
            upper = np.quantile(values, 0.999, axis=0) + workspace_margin
            # Sparse pilot tasks use the global training envelope until enough
            # task-specific frames have been observed.
            if len(values) < 500:
                lower, upper = global_lower, global_upper
        else:
            lower, upper = global_lower, global_upper
        task_workspace[task] = {
            "lower_xyz": lower.astype(float).tolist(),
            "upper_xyz": upper.astype(float).tolist(),
        }
    payload = {
        "schema": "sparseroute-wam.rlbench-eiwam-manifest.v1",
        "protocol": "mt15_v1",
        "protocol_manifest": str(args.protocol_manifest.resolve()),
        "protocol_manifest_sha256": file_sha256(args.protocol_manifest),
        "upstream_commit": protocol["upstream_commit"],
        "converted_root": str(root),
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "tasks": tasks,
        "state_representation": args.state_representation,
        "persistent_initial_frame": bool(args.persistent_initial_frame),
        "collection_complete": complete,
        "task_episode_counts": task_counts,
        "offline_split_contract": {
            "train_episode_indices": [0, args.train_episodes_per_task - 1],
            "validation_episode_indices": [args.train_episodes_per_task, args.total_episodes_per_task - 1],
            "sealed_test": "closed-loop seeds 750000-750099 only; never present in this training manifest",
        },
        "temporal_contract": {
            "context_frames": int(config["context_frames"]),
            "horizon": int(config["horizon"]),
            "frame_interval": args.frame_interval,
            "window_stride": args.window_stride,
            "image_size": args.image_size,
        },
        "normalization": {
            "train": normalizer.to_dict(),
            "train_frames": train_frames,
            "train_gripper_open_rate": gripper_open / train_frames,
        },
        "action_safety_contract": {
            "source": "train_split_only",
            "translation_abs_q999_xyz": translation_abs_limit.astype(float).tolist(),
            "rotation_norm_q999": rotation_norm_limit,
            "workspace_quantiles": [0.001, 0.999],
            "workspace_margin_m": workspace_margin,
            "global_workspace": {
                "lower_xyz": global_lower.astype(float).tolist(),
                "upper_xyz": global_upper.astype(float).tolist(),
            },
            "task_workspace": task_workspace,
        },
        "episodes": sorted(episodes, key=lambda item: (tasks.index(item["task"]), item["episode_index"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps({
        "episodes": len(episodes), "train_frames": train_frames,
        "collection_complete": complete, "task_episode_counts": task_counts,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
