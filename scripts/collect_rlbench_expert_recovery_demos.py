#!/usr/bin/env python3
"""Collect RLBench scripted-expert continuations from perturbed train starts.

Only optimization episode indices 0..63 are accepted. The resulting real
simulator observations and future actions are training data, never an
inference-time trajectory route or a benchmark rollout.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image


DIRECTIONS = np.asarray([
    [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
], dtype=np.float32)


def complete(path: Path) -> bool:
    metadata = path / "metadata.json"
    if not metadata.exists():
        return False
    try:
        row = json.loads(metadata.read_text())
        frames = int(row["frames"])
        return (
            frames >= 14
            and np.load(path / "actions.npy", mmap_mode="r").shape == (frames, 7)
            and np.load(path / "qpos.npy", mmap_mode="r").shape == (frames, 8)
            and np.load(path / "ee_pose.npy", mmap_mode="r").shape == (frames, 7)
            and len(list((path / "head_images").glob("*.png"))) == frames
            and len(list((path / "left_wrist_images").glob("*.png"))) == frames
        )
    except (OSError, ValueError, KeyError):
        return False


def observation_config(image_size: int):
    from rlbench.observation_config import ObservationConfig
    config = ObservationConfig()
    config.set_all(False)
    config.front_camera.rgb = True
    config.wrist_camera.rgb = True
    config.front_camera.image_size = [image_size, image_size]
    config.wrist_camera.image_size = [image_size, image_size]
    config.gripper_pose = True
    config.gripper_open = True
    config.joint_positions = True
    return config


def save_demo(path: Path, demo, *, provenance: dict, action_adapter) -> None:
    frames = len(demo)
    poses = np.stack([
        np.asarray(obs.gripper_pose, dtype=np.float32) for obs in demo
    ])
    qpos = np.stack([
        np.concatenate((np.asarray(obs.joint_positions, dtype=np.float32),
                        [float(obs.gripper_open >= 0.5)])) for obs in demo
    ]).astype(np.float32)
    if frames < 14 or poses.shape != (frames, 7) or qpos.shape != (frames, 8):
        raise ValueError("recovery demo has invalid temporal/state shape")
    actions = np.zeros((frames, 7), dtype=np.float32)
    for index in range(frames - 1):
        absolute = np.concatenate((poses[index + 1], [qpos[index + 1, -1]]))
        actions[index] = action_adapter.absolute_action_to_latent(
            absolute, poses[index]
        )
    actions[-1, -1] = qpos[-1, -1]
    if not all(np.isfinite(value).all() for value in (poses, qpos, actions)):
        raise ValueError("recovery demo contains nonfinite state/action")
    path.mkdir(parents=True, exist_ok=False)
    front_dir = path / "head_images"
    wrist_dir = path / "left_wrist_images"
    front_dir.mkdir()
    wrist_dir.mkdir()
    for index, obs in enumerate(demo):
        Image.fromarray(np.asarray(obs.front_rgb, dtype=np.uint8)).save(
            front_dir / f"{index:06d}.png"
        )
        Image.fromarray(np.asarray(obs.wrist_rgb, dtype=np.uint8)).save(
            wrist_dir / f"{index:06d}.png"
        )
    np.save(path / "actions.npy", actions)
    np.save(path / "qpos.npy", qpos)
    np.save(path / "ee_pose.npy", poses)
    metadata = {
        **provenance,
        "frames": frames,
        "action_representation": "eiwam_latent7",
        "smoke_test_representative": False,
        "task_name": provenance["task"],
        "native_episode": f"episode{provenance['episode_index']}",
    }
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if not complete(path):
        raise RuntimeError(f"saved recovery demo failed validation: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-start", type=int, required=True)
    parser.add_argument("--episode-end", type=int, required=True)
    parser.add_argument("--variants", type=int, default=3)
    parser.add_argument("--perturb-m", type=float, default=0.01)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.episode_start < args.episode_end <= 64:
        raise ValueError("only optimization episodes 0..63 may be collected")
    if not 1 <= args.variants <= len(DIRECTIONS):
        raise ValueError("variants must be in 1..6")
    if not 0 < args.perturb_m <= 0.03:
        raise ValueError("perturbation must be in (0, 30mm]")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported EI-WAM manifest")
    records = {
        int(row["episode_index"]): row for row in manifest["episodes"]
        if row["task"] == args.task and row["split"] == "train"
    }
    for index in range(args.episode_start, args.episode_end):
        row = records.get(index)
        if row is None or int(row["seed"]) != 730000 + index:
            raise ValueError(f"missing locked train-only episode {index}")
    sys.path.insert(0, str(args.rlbench_root / "rlbench_upstream"))
    sys.path.insert(0, str(args.rlbench_root / "controlvla_eval"))
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class
    import rlbench_action_adapter

    env = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=observation_config(int(manifest["temporal_contract"]["image_size"])),
        headless=True,
    )
    env.launch()
    collected = skipped = failed = 0
    try:
        task = env.get_task(name_to_task_class(args.task))
        for source_index in range(args.episode_start, args.episode_end):
            row = records[source_index]
            seed = int(row["seed"])
            for variant_index in range(args.variants):
                new_index = 1000 + source_index * 16 + variant_index
                name = f"{args.task}__variation{row['variation']}__episode{new_index}"
                path = args.output_root / name
                if complete(path):
                    skipped += 1
                    continue
                if path.exists():
                    raise RuntimeError(f"incomplete output exists; inspect before retry: {path}")
                random.seed(seed)
                np.random.seed(seed)
                task.set_variation(int(row["variation"]))
                _, start = task.reset()
                start_pose = np.asarray(start.gripper_pose, dtype=np.float32)
                absolute = np.concatenate((start_pose, [float(start.gripper_open >= 0.5)])).astype(np.float32)
                absolute[:3] += args.perturb_m * DIRECTIONS[variant_index]
                try:
                    shifted, _, _ = task.step(absolute)
                    demo = task._scene.get_demo(record=True, randomly_place=False)
                    success, _ = task._task.success()
                    if not success:
                        raise RuntimeError("scripted expert did not succeed")
                    shifted_pose = np.asarray(shifted.gripper_pose, dtype=np.float32)
                    first_pose = np.asarray(demo[0].gripper_pose, dtype=np.float32)
                    if np.linalg.norm(first_pose[:3] - shifted_pose[:3]) > 0.002:
                        raise RuntimeError("expert demo did not start at the perturbed state")
                    actual_perturb = float(np.linalg.norm(shifted_pose[:3] - start_pose[:3]))
                    if not 0.5 * args.perturb_m <= actual_perturb <= 1.5 * args.perturb_m:
                        raise RuntimeError(f"unexpected actual perturbation {actual_perturb}")
                    save_demo(path, demo, provenance={
                        "schema": "sparseroute-wam.rlbench-expert-recovery-demo.v1",
                        "split": "train", "task": args.task,
                        "variation": int(row["variation"]),
                        "episode_index": new_index,
                        "origin_train_episode_index": source_index,
                        "origin_train_seed": seed,
                        "perturbation_xyz_m": (shifted_pose[:3] - start_pose[:3]).tolist(),
                        "expert_final_success": True,
                        "benchmark_evaluation": False,
                        "official_validation_used": False,
                        "sealed_test_used": False,
                    }, action_adapter=rlbench_action_adapter)
                    collected += 1
                    print(json.dumps({"event": "collected", "task": args.task,
                                      "source_index": source_index, "variant": variant_index,
                                      "frames": len(demo), "path": str(path)}), flush=True)
                except Exception as error:
                    failed += 1
                    print(json.dumps({"event": "failed", "task": args.task,
                                      "source_index": source_index, "variant": variant_index,
                                      "error": f"{type(error).__name__}: {error}"}), flush=True)
    finally:
        env.shutdown()
    print(json.dumps({"collected": collected, "skipped": skipped,
                      "failed": failed, "source_train_range": [args.episode_start, args.episode_end - 1]}))


if __name__ == "__main__":
    main()
