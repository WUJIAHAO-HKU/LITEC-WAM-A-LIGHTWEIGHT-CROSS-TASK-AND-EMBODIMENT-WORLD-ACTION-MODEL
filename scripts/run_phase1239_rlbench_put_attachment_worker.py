#!/usr/bin/env python3
"""One Put rollout with observation-gated body alignment and attachment retry."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase822_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEED = int(os.environ["EIWAM_PUT_SEED"])
LABEL = os.environ.get("EIWAM_PUT_LABEL", "body_attachment_retry")

runner = base.runner
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = base.runner.evaluation_shell


def policy_command(adapter: Path, port: int) -> list[str]:
    return list(parent_policy_command(adapter, port)) + [
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-grasp-yaw-alignment",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-body-attachment-retry",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 220", 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1239_rlbench_put_attachment_screen" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1239-put-attachment-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1239_put_attachment_recovery": {
        "selection_seed": SEED,
        "initial_body_alignment": True,
        "grasp_yaw_alignment": True,
        "observation_gated_retry": True,
        "maximum_retries": 1,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
