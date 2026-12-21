#!/usr/bin/env python3
"""Convert only frozen RLBench train episodes into trajectory-route NPZ files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--max-train-episode-index", type=int, default=79)
    return parser.parse_args()


def load_rgb_sequence(directory: Path, expected: int) -> np.ndarray:
    paths = sorted(directory.glob("*.png"))
    if len(paths) != expected:
        raise ValueError(f"{directory}: expected {expected} frames, found {len(paths)}")
    images = [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in paths]
    if len({image.shape for image in images}) != 1:
        raise ValueError(f"{directory}: inconsistent RGB shapes")
    return np.stack(images)


def complete(path: Path, task: str, episode_index: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as episode:
            metadata = json.loads(str(episode["metadata"]))
            length = len(episode["ee_pose"])
            return (
                metadata.get("source") == "eiwam_mt15_v1_latent"
                and metadata.get("task") == task
                and int(metadata.get("episode_index", -1)) == episode_index
                and length > 1
                and len(episode["front_rgb"]) == length
                and len(episode["wrist_rgb"]) == length
                and len(episode["gripper"]) == length
            )
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    if args.max_train_episode_index != 79:
        raise ValueError("strict MT15_V1 route conversion is fixed to train episodes 0..79")
    converted = 0
    skipped = 0
    for task in args.tasks:
        for episode_index in range(args.max_train_episode_index + 1):
            source = args.latent_root / f"{task}__variation0__episode{episode_index}"
            output = args.output_root / task / "variation0" / f"episode{episode_index}.npz"
            if complete(output, task, episode_index):
                skipped += 1
                continue
            ee_pose = np.load(source / "ee_pose.npy").astype(np.float32, copy=False)
            qpos = np.load(source / "qpos.npy").astype(np.float32, copy=False)
            if ee_pose.ndim != 2 or ee_pose.shape[1] != 7 or qpos.ndim != 2:
                raise ValueError(f"{source}: invalid pose/qpos shape")
            length = len(ee_pose)
            if len(qpos) != length or qpos.shape[1] < 8:
                raise ValueError(f"{source}: pose/qpos length mismatch")
            gripper = qpos[:, -1].astype(np.float32, copy=False)
            if not np.all(np.isfinite(ee_pose)) or not np.all(np.isfinite(gripper)):
                raise ValueError(f"{source}: NaN/Inf in trajectory")
            front_rgb = load_rgb_sequence(source / "head_images", length)
            wrist_rgb = load_rgb_sequence(source / "left_wrist_images", length)
            metadata = {
                "source": "eiwam_mt15_v1_latent",
                "protocol": "mt15_v1",
                "split": "train",
                "task": task,
                "variation": 0,
                "episode_index": episode_index,
                "allowed_episode_indices": [0, 79],
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            temporary = output.with_name(f".{output.name}.partial-{os.getpid()}.npz")
            np.savez_compressed(
                temporary,
                front_rgb=front_rgb,
                wrist_rgb=wrist_rgb,
                ee_pose=ee_pose,
                gripper=gripper,
                metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            )
            os.replace(temporary, output)
            converted += 1
            print(f"converted {task} episode{episode_index}", flush=True)
    print(json.dumps({"converted": converted, "skipped": skipped}, sort_keys=True))


if __name__ == "__main__":
    main()
