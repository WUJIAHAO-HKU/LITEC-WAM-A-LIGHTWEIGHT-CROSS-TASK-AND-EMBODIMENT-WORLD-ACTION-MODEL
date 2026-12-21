#!/usr/bin/env python3
"""Create a frozen evaluator-only RLBench development state bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np


RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
PAPER_ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(RL_ROOT / "controlvla_eval"))
sys.path.insert(0, str(RL_ROOT / "rlbench_upstream"))

from run_rlbench_eval import make_observation_config, task_class  # noqa: E402
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa: E402
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa: E402
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa: E402
from rlbench.environment import Environment  # noqa: E402


def array_digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=730072)
    parser.add_argument("--seed-end", type=int, default=730079)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    train_start, train_end = manifest["selection_policy"]["seed_ranges"]["train"]
    if not train_start <= args.seed_start <= args.seed_end <= train_end:
        raise ValueError("development state bank must stay inside the train seed range")
    variations = manifest["variation_policy"]["task_variations"]
    tasks = [entry["task"] for entry in manifest["tasks"]]
    random.seed(args.seed_start)
    np.random.seed(args.seed_start)
    environment = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True), headless=True,
    )
    environment.launch()
    rows = []
    try:
        for task_name in tasks:
            variation = int(variations[task_name])
            task_env = environment.get_task(task_class(task_name))
            for seed in range(args.seed_start, args.seed_end + 1):
                random.seed(seed)
                np.random.seed(seed)
                rng_state = np.random.get_state()
                task_env.set_variation(variation)
                _, observation = task_env.reset()
                reset_attempts = int(task_env._scene._attempts) + 1
                destination = (
                    args.output / task_name / f"variation{variation}"
                    / f"seed{seed}.npz"
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    destination,
                    schema=np.asarray("eiwam.rlbench-fixed-reset-state.v1"),
                    task=np.asarray(task_name), variation=np.asarray(variation, np.int64),
                    seed=np.asarray(seed, np.int64),
                    rng_algorithm=np.asarray(rng_state[0]),
                    rng_keys=np.asarray(rng_state[1], np.uint32),
                    rng_position=np.asarray(rng_state[2], np.int64),
                    rng_has_gauss=np.asarray(rng_state[3], np.int64),
                    rng_cached_gaussian=np.asarray(rng_state[4], np.float64),
                    reset_attempts=np.asarray(reset_attempts, np.int64),
                    front_rgb_sha256=np.asarray(
                        array_digest(np.asarray(observation.front_rgb, np.uint8))
                    ),
                    front_point_cloud_sha256=np.asarray(
                        array_digest(np.asarray(observation.front_point_cloud, np.float32))
                    ),
                    evaluator_only=np.asarray(True),
                    policy_privileged_state_used=np.asarray(False),
                    official_validation_used=np.asarray(False),
                    sealed_test_used=np.asarray(False),
                )
                rows.append({"task": task_name, "variation": variation, "seed": seed})
                print(f"[state-bank] {task_name} v{variation} seed={seed}", flush=True)
    finally:
        environment.shutdown()
    summary = {
        "schema": "eiwam.rlbench-fixed-reset-state-bank.v1",
        "protocol": manifest["protocol"],
        "manifest": str(args.manifest.resolve()),
        "seed_range": [args.seed_start, args.seed_end],
        "entries": len(rows),
        "tasks": tasks,
        "evaluator_only": True,
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
