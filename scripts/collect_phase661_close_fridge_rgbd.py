#!/usr/bin/env python3
"""Collect protocol-safe optimization/selection RGB-D data for CloseFridge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def make_observation_config(image_size: int):
    from pyrep.const import RenderMode
    from rlbench.observation_config import ObservationConfig

    config = ObservationConfig()
    config.set_all(False)
    for camera in (config.front_camera, config.wrist_camera):
        camera.rgb = True
        camera.depth = True
        camera.depth_in_meters = True
        camera.image_size = [image_size, image_size]
        camera.render_mode = RenderMode.OPENGL3
    config.joint_positions = True
    config.gripper_open = True
    config.gripper_pose = True
    return config


def stack_misc(demo, camera: str, field: str) -> np.ndarray:
    key = f"{camera}_camera_{field}"
    return np.stack([np.asarray(obs.misc[key], dtype=np.float32) for obs in demo])


def save_episode(demo, output: Path, metadata: dict) -> None:
    front_rgb = np.stack([np.asarray(obs.front_rgb, np.uint8) for obs in demo])
    wrist_rgb = np.stack([np.asarray(obs.wrist_rgb, np.uint8) for obs in demo])
    front_depth = np.stack([np.asarray(obs.front_depth, np.float32) for obs in demo])
    wrist_depth = np.stack([np.asarray(obs.wrist_depth, np.float32) for obs in demo])
    ee_pose = np.stack([np.asarray(obs.gripper_pose, np.float32) for obs in demo])
    gripper = np.asarray([float(obs.gripper_open) for obs in demo], np.float32)
    joints = np.stack([np.asarray(obs.joint_positions, np.float32) for obs in demo])
    if not all(np.all(np.isfinite(x)) for x in (front_depth, wrist_depth, ee_pose, joints)):
        raise ValueError("RGB-D demonstration contains NaN/Inf")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.partial-{os.getpid()}.npz")
    np.savez_compressed(
        temporary,
        front_rgb=front_rgb,
        wrist_rgb=wrist_rgb,
        front_depth=front_depth.astype(np.float16),
        wrist_depth=wrist_depth.astype(np.float16),
        ee_pose=ee_pose,
        gripper=gripper,
        joint_positions=joints,
        front_extrinsics=stack_misc(demo, "front", "extrinsics"),
        front_intrinsics=stack_misc(demo, "front", "intrinsics"),
        wrist_extrinsics=stack_misc(demo, "wrist", "extrinsics"),
        wrist_intrinsics=stack_misc(demo, "wrist", "intrinsics"),
        metadata=np.asarray(json.dumps(metadata)),
    )
    os.replace(temporary, output)


def is_complete(path: Path, seed: int, image_size: int) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            frames = len(data["ee_pose"])
            return (
                int(meta["seed"]) == seed
                and frames > 1
                and tuple(data["front_depth"].shape) == (frames, image_size, image_size)
                and tuple(data["wrist_depth"].shape) == (frames, image_size, image_size)
            )
    except Exception:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--episode-end", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--display", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.display:
        os.environ["DISPLAY"] = args.display
    if not 0 <= args.episode_start < args.episode_end <= 72:
        raise ValueError("Phase661 may collect only optimization 0..63 and selection 64..71")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("protocol") != "mt15_v1":
        raise ValueError("expected frozen mt15_v1 manifest")
    entries = {str(row["task"]): row for row in manifest["tasks"]}
    unknown = set(args.tasks) - set(entries)
    if unknown:
        raise ValueError(f"unknown task(s): {sorted(unknown)}")
    train_lower, train_upper = manifest["selection_policy"]["seed_ranges"]["train"]
    if args.episode_end > train_upper - train_lower + 1:
        raise ValueError("episode range exceeds frozen train seed range")

    benchmark = Path(os.environ["RL_BENCHMARK_ROOT"]).resolve()
    upstream = benchmark / "rlbench_upstream"
    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(benchmark / "controlvla_eval"))
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import JointVelocity
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    env = Environment(
        MoveArmThenGripper(JointVelocity(), Discrete()),
        obs_config=make_observation_config(args.image_size), headless=True,
    )
    env.launch()
    completed = skipped = failed = 0
    try:
        for task_name in args.tasks:
            row = entries[task_name]
            variation = int(row["variation"])
            task = env.get_task(name_to_task_class(task_name))
            task.set_variation(variation)
            np.random.seed(int(train_lower))
            task.reset()
            for episode_index in range(args.episode_start, args.episode_end):
                seed = int(train_lower + episode_index)
                output = args.output_root / task_name / f"variation{variation}" / f"episode{episode_index}.npz"
                if is_complete(output, seed, args.image_size):
                    skipped += 1
                    continue
                last_error = None
                for attempt in range(1, args.max_attempts + 1):
                    try:
                        np.random.seed(seed)
                        demo, = task.get_demos(amount=1, live_demos=True)
                        save_episode(demo, output, {
                            "schema": "sparseroute-wam.rlbench-rgbd-episode.v1",
                            "protocol": "mt15_v1",
                            "source_split": (
                                "optimization" if episode_index < 64
                                else "offline_selection"
                            ),
                            "validation_data_used": False, "test_data_used": False,
                            "task": task_name, "variation": variation,
                            "episode_index": episode_index, "seed": seed,
                            "image_size": args.image_size, "attempt": attempt,
                        })
                        completed += 1; last_error = None
                        print(f"[rgbd] task={task_name} episode={episode_index} seed={seed} frames={len(demo)}", flush=True)
                        break
                    except Exception as exc:
                        last_error = exc
                if last_error is not None:
                    failed += 1
                    print(f"[rgbd-fail] task={task_name} episode={episode_index}: {type(last_error).__name__}: {last_error}", flush=True)
    finally:
        env.shutdown()
    print(f"[rgbd] completed={completed} skipped={skipped} failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
