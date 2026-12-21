#!/usr/bin/env python3
"""One Put selection-seed rollout for observation-only two-point carry registration."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase822_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEED = int(os.environ["EIWAM_PUT_SEED"])
LABEL = os.environ.get("EIWAM_PUT_LABEL", "two_point_no_bias")

runner = base.runner
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = base.runner.evaluation_shell


def policy_command(adapter: Path, port: int) -> list[str]:
    return list(parent_policy_command(adapter, port)) + [
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-position-tolerance", "0.002",
        "--trajectory-route-put-wrist-carry-servo",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 160", 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1238_rlbench_put_two_point_screen" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1238-put-two-point-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1238_put_two_point_registration": {
        "selection_seed": SEED,
        "live_wrist_rgbd": True,
        "fixed_axis_bias_m": 0.0,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
