#!/usr/bin/env python3
"""Replay every frozen development reset and require exact sensor hashes."""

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


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--state-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    variations = manifest["variation_policy"]["task_variations"]
    bank_summary = json.loads((args.state_bank / "summary.json").read_text())
    seed_start, seed_end = bank_summary["seed_range"]
    random.seed(seed_start)
    np.random.seed(seed_start)
    environment = Environment(
        MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=make_observation_config(64, True), headless=True,
    )
    environment.launch()
    checked, mismatches = 0, []
    try:
        for task_name in bank_summary["tasks"]:
            variation = int(variations[task_name])
            task_env = environment.get_task(task_class(task_name))
            for seed in range(seed_start, seed_end + 1):
                entry = args.state_bank / task_name / f"variation{variation}" / f"seed{seed}.npz"
                with np.load(entry, allow_pickle=False) as artifact:
                    state = (
                        str(np.asarray(artifact["rng_algorithm"]).item()),
                        np.asarray(artifact["rng_keys"], np.uint32),
                        int(np.asarray(artifact["rng_position"]).item()),
                        int(np.asarray(artifact["rng_has_gauss"]).item()),
                        float(np.asarray(artifact["rng_cached_gaussian"]).item()),
                    )
                    attempts = int(np.asarray(artifact["reset_attempts"]).item())
                    expected_rgb = str(np.asarray(artifact["front_rgb_sha256"]).item())
                    expected_points = str(
                        np.asarray(artifact["front_point_cloud_sha256"]).item()
                    )
                random.seed(seed)
                np.random.set_state(state)
                task_env.set_variation(variation)

                class FixedResetReplay:
                    num_reset_attempts = attempts

                _, observation = task_env.reset(FixedResetReplay())
                actual_rgb = digest(np.asarray(observation.front_rgb, np.uint8))
                actual_points = digest(np.asarray(observation.front_point_cloud, np.float32))
                checked += 1
                if actual_rgb != expected_rgb or actual_points != expected_points:
                    mismatches.append({
                        "task": task_name, "variation": variation, "seed": seed,
                        "expected_rgb": expected_rgb, "actual_rgb": actual_rgb,
                        "expected_points": expected_points, "actual_points": actual_points,
                    })
                print(
                    f"[state-bank-verify] {task_name} seed={seed} "
                    f"match={actual_rgb == expected_rgb and actual_points == expected_points}",
                    flush=True,
                )
    finally:
        environment.shutdown()
    payload = {
        "schema": "eiwam.rlbench-fixed-reset-state-bank-verification.v1",
        "checked": checked,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "verified": checked == int(bank_summary["entries"]) and not mismatches,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
