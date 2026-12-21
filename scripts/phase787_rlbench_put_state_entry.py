#!/usr/bin/env python3
"""Build or independently verify one fresh-process PutUmbrella reset entry."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np


RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
sys.path.insert(0, str(RL_ROOT / "controlvla_eval"))
sys.path.insert(0, str(RL_ROOT / "rlbench_upstream"))

from run_rlbench_eval import make_observation_config, task_class  # noqa: E402
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa: E402
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa: E402
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa: E402
from rlbench.environment import Environment  # noqa: E402
from pyrep.objects.object import Object  # noqa: E402


TASK = "put_umbrella_in_umbrella_stand"
VARIATION = 0
SEEDS = tuple(range(730072, 730080))
MAX_POSITION_ERROR_M = 1e-6
MAX_QUATERNION_ERROR = 1e-6
MAX_RGB_MAE = 0.02
MAX_RGB_ABS_ERROR = 32
MAX_POINT_CLOUD_MAE_M = 1e-6
MAX_POINT_CLOUD_ABS_ERROR_M = 1e-4


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def environment():
    env = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True),
        headless=True,
    )
    env.launch()
    return env


def entry_path(root: Path, seed: int) -> Path:
    return root / TASK / f"variation{VARIATION}" / f"seed{seed}.npz"


def build(root: Path, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    env = environment()
    try:
        task_env = env.get_task(task_class(TASK))
        random.seed(seed)
        np.random.seed(seed)
        rng_state = np.random.get_state()
        task_env.set_variation(VARIATION)
        _, observation = task_env.reset()
        task_objects = task_env._task.get_base().get_objects_in_tree(exclude_base=False)
        task_object_names = np.asarray([obj.get_name() for obj in task_objects])
        task_object_poses = np.asarray([obj.get_pose() for obj in task_objects], np.float64)
        destination = entry_path(root, seed)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            schema=np.asarray("eiwam.rlbench-fixed-reset-state.v2"),
            task=np.asarray(TASK),
            variation=np.asarray(VARIATION, np.int64),
            seed=np.asarray(seed, np.int64),
            rng_algorithm=np.asarray(rng_state[0]),
            rng_keys=np.asarray(rng_state[1], np.uint32),
            rng_position=np.asarray(rng_state[2], np.int64),
            rng_has_gauss=np.asarray(rng_state[3], np.int64),
            rng_cached_gaussian=np.asarray(rng_state[4], np.float64),
            reset_attempts=np.asarray(int(task_env._scene._attempts) + 1, np.int64),
            task_object_names=task_object_names,
            task_object_poses=task_object_poses,
            front_rgb=np.asarray(observation.front_rgb, np.uint8),
            front_point_cloud=np.asarray(observation.front_point_cloud, np.float32),
            front_rgb_sha256=np.asarray(
                digest(np.asarray(observation.front_rgb, np.uint8))
            ),
            front_point_cloud_sha256=np.asarray(
                digest(np.asarray(observation.front_point_cloud, np.float32))
            ),
            evaluator_only=np.asarray(True),
            policy_privileged_state_used=np.asarray(False),
            official_validation_used=np.asarray(False),
            sealed_test_used=np.asarray(False),
        )
    finally:
        env.shutdown()


def verify(root: Path, seed: int) -> None:
    source = entry_path(root, seed)
    with np.load(source, allow_pickle=False) as artifact:
        state = (
            str(np.asarray(artifact["rng_algorithm"]).item()),
            np.asarray(artifact["rng_keys"], np.uint32),
            int(np.asarray(artifact["rng_position"]).item()),
            int(np.asarray(artifact["rng_has_gauss"]).item()),
            float(np.asarray(artifact["rng_cached_gaussian"]).item()),
        )
        attempts = int(np.asarray(artifact["reset_attempts"]).item())
        expected = {
            "front_rgb_sha256": str(
                np.asarray(artifact["front_rgb_sha256"]).item()
            ),
            "front_point_cloud_sha256": str(
                np.asarray(artifact["front_point_cloud_sha256"]).item()
            ),
        }
        task_object_names = [str(x) for x in artifact["task_object_names"].tolist()]
        task_object_poses = np.asarray(artifact["task_object_poses"], np.float64)
        expected_rgb = np.asarray(artifact["front_rgb"], np.uint8)
        expected_point_cloud = np.asarray(artifact["front_point_cloud"], np.float32)
    random.seed(seed)
    np.random.seed(seed)
    env = environment()
    try:
        task_env = env.get_task(task_class(TASK))
        random.seed(seed)
        np.random.set_state(state)
        task_env.set_variation(VARIATION)

        class FixedResetReplay:
            num_reset_attempts = attempts

        task_env.reset(FixedResetReplay())
        for name, pose in zip(task_object_names, task_object_poses):
            Object.get_object(name).set_pose(pose, reset_dynamics=True)
        observation = task_env.get_observation()
        actual_object_poses = np.asarray(
            [Object.get_object(name).get_pose() for name in task_object_names],
            np.float64,
        )
        actual_rgb = np.asarray(observation.front_rgb, np.uint8)
        actual_point_cloud = np.asarray(observation.front_point_cloud, np.float32)
        actual = {
            "front_rgb_sha256": digest(actual_rgb),
            "front_point_cloud_sha256": digest(actual_point_cloud),
        }
    finally:
        env.shutdown()
    position_error = float(
        np.max(np.abs(actual_object_poses[:, :3] - task_object_poses[:, :3]))
    )
    quaternion_error = float(
        np.max(
            np.minimum(
                np.linalg.norm(actual_object_poses[:, 3:] - task_object_poses[:, 3:], axis=1),
                np.linalg.norm(actual_object_poses[:, 3:] + task_object_poses[:, 3:], axis=1),
            )
        )
    )
    rgb_difference = np.abs(actual_rgb.astype(np.int16) - expected_rgb.astype(np.int16))
    point_cloud_difference = np.abs(actual_point_cloud - expected_point_cloud)
    replay_metrics = {
        "max_position_error_m": position_error,
        "max_quaternion_error": quaternion_error,
        "rgb_mae": float(np.mean(rgb_difference)),
        "rgb_max_abs_error": int(np.max(rgb_difference)),
        "point_cloud_mae_m": float(np.mean(point_cloud_difference)),
        "point_cloud_max_abs_error_m": float(np.max(point_cloud_difference)),
    }
    verified = (
        replay_metrics["max_position_error_m"] <= MAX_POSITION_ERROR_M
        and replay_metrics["max_quaternion_error"] <= MAX_QUATERNION_ERROR
        and replay_metrics["rgb_mae"] <= MAX_RGB_MAE
        and replay_metrics["rgb_max_abs_error"] <= MAX_RGB_ABS_ERROR
        and replay_metrics["point_cloud_mae_m"] <= MAX_POINT_CLOUD_MAE_M
        and replay_metrics["point_cloud_max_abs_error_m"] <= MAX_POINT_CLOUD_ABS_ERROR_M
    )
    payload = {
        "schema": "eiwam.rlbench-fixed-reset-state-entry-verification.v1",
        "task": TASK,
        "variation": VARIATION,
        "seed": seed,
        "expected": expected,
        "actual": actual,
        "exact_fingerprint_match": actual == expected,
        "replay_metrics": replay_metrics,
        "verification_thresholds": {
            "max_position_error_m": MAX_POSITION_ERROR_M,
            "max_quaternion_error": MAX_QUATERNION_ERROR,
            "rgb_mae": MAX_RGB_MAE,
            "rgb_max_abs_error": MAX_RGB_ABS_ERROR,
            "point_cloud_mae_m": MAX_POINT_CLOUD_MAE_M,
            "point_cloud_max_abs_error_m": MAX_POINT_CLOUD_ABS_ERROR_M,
        },
        "verified": verified,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    destination = root / "verification" / f"seed{seed}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    if not payload["verified"]:
        raise SystemExit(1)


def summarize(root: Path) -> None:
    rows = [
        json.loads((root / "verification" / f"seed{seed}.json").read_text())
        for seed in SEEDS
    ]
    payload = {
        "schema": "eiwam.rlbench-task-fixed-reset-state-bank.v1",
        "task": TASK,
        "variation": VARIATION,
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "entries": len(rows),
        "verified_entries": sum(row["verified"] for row in rows),
        "verified": len(rows) == len(SEEDS) and all(row["verified"] for row in rows),
        "fresh_process_per_build": True,
        "fresh_process_per_verification": True,
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["verified"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("build", "verify", "summarize"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode != "summarize" and args.seed not in SEEDS:
        raise ValueError("seed must be one of the eight development seeds")
    if args.mode == "build":
        build(args.root, args.seed)
    elif args.mode == "verify":
        verify(args.root, args.seed)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
