#!/usr/bin/env python3
"""One Put selection-seed rollout for the train-only sparse carry pose expert."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase822_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEED = int(os.environ["EIWAM_PUT_SEED"])
LABEL = os.environ.get("EIWAM_PUT_LABEL", "orientation_only")
CHECKPOINT = Path(os.environ["EIWAM_PUT_POSE_CHECKPOINT"])
MODE = os.environ.get("EIWAM_PUT_POSE_MODE", "orientation_only")
if MODE not in {"orientation_only", "full_pose"}:
    raise ValueError(f"unsupported EIWAM_PUT_POSE_MODE={MODE}")

runner = base.runner
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = base.runner.evaluation_shell


def policy_command(adapter: Path, port: int) -> list[str]:
    command = list(parent_policy_command(adapter, port))
    command += [
        "--trajectory-route-put-carry-pose-expert", str(CHECKPOINT),
        "--trajectory-route-put-carry-pose-max-rotation", "0.500000",
        "--trajectory-route-put-carry-pose-max-visual-z", "50.000000",
    ]
    if MODE == "orientation_only":
        command.append("--trajectory-route-put-carry-pose-orientation-only")
    return command


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 160", 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1236_rlbench_put_carry_pose_screen" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1236-put-carry-pose-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1236_put_carry_pose": {
        "selection_seed": SEED,
        "checkpoint": str(CHECKPOINT),
        "orientation_only": MODE == "orientation_only",
        "mode": MODE,
        "maximum_rotation_rad": 0.5,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
