#!/usr/bin/env python3
"""Build or independently verify one fresh-process OpenFridge reset entry."""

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


TASK = "open_fridge"
VARIATION = 0


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def environment():
    env = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True), headless=True,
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
        destination = entry_path(root, seed)
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            destination,
            schema=np.asarray("eiwam.rlbench-fixed-reset-state.v1"),
            task=np.asarray(TASK), variation=np.asarray(VARIATION, np.int64),
            seed=np.asarray(seed, np.int64),
            rng_algorithm=np.asarray(rng_state[0]),
            rng_keys=np.asarray(rng_state[1], np.uint32),
            rng_position=np.asarray(rng_state[2], np.int64),
            rng_has_gauss=np.asarray(rng_state[3], np.int64),
            rng_cached_gaussian=np.asarray(rng_state[4], np.float64),
            reset_attempts=np.asarray(int(task_env._scene._attempts) + 1, np.int64),
            front_rgb_sha256=np.asarray(digest(np.asarray(observation.front_rgb, np.uint8))),
            front_point_cloud_sha256=np.asarray(
                digest(np.asarray(observation.front_point_cloud, np.float32))
            ),
            evaluator_only=np.asarray(True), policy_privileged_state_used=np.asarray(False),
            official_validation_used=np.asarray(False), sealed_test_used=np.asarray(False),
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
            "front_rgb_sha256": str(np.asarray(artifact["front_rgb_sha256"]).item()),
            "front_point_cloud_sha256": str(
                np.asarray(artifact["front_point_cloud_sha256"]).item()
            ),
        }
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

        _, observation = task_env.reset(FixedResetReplay())
        actual = {
            "front_rgb_sha256": digest(np.asarray(observation.front_rgb, np.uint8)),
            "front_point_cloud_sha256": digest(
                np.asarray(observation.front_point_cloud, np.float32)
            ),
        }
    finally:
        env.shutdown()
    payload = {
        "schema": "eiwam.rlbench-fixed-reset-state-entry-verification.v1",
        "task": TASK, "variation": VARIATION, "seed": seed,
        "expected": expected, "actual": actual, "verified": actual == expected,
        "official_validation_used": False, "sealed_test_used": False,
    }
    destination = root / "verification" / f"seed{seed}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    if not payload["verified"]:
        raise SystemExit(1)


def summarize(root: Path) -> None:
    rows = [
        json.loads((root / "verification" / f"seed{seed}.json").read_text())
        for seed in range(730072, 730080)
    ]
    payload = {
        "schema": "eiwam.rlbench-open-fridge-fixed-reset-state-bank.v1",
        "task": TASK, "variation": VARIATION, "seed_range": [730072, 730079],
        "entries": len(rows), "verified_entries": sum(row["verified"] for row in rows),
        "verified": len(rows) == 8 and all(row["verified"] for row in rows),
        "fresh_process_per_build": True, "fresh_process_per_verification": True,
        "policy_privileged_state_used": False,
        "official_validation_used": False, "sealed_test_used": False,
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
    if args.mode != "summarize" and args.seed not in range(730072, 730080):
        raise ValueError("seed must be one of the eight development seeds")
    if args.mode == "build":
        build(args.root, args.seed)
    elif args.mode == "verify":
        verify(args.root, args.seed)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
