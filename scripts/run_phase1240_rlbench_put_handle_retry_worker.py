#!/usr/bin/env python3
"""One Put rollout with RGB-D handle alignment and observable attachment retry."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase822_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEED = int(os.environ["EIWAM_PUT_SEED"])
LABEL = os.environ.get("EIWAM_PUT_LABEL", "handle_retry")

runner = base.runner
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = base.runner.evaluation_shell


def policy_command(adapter: Path, port: int) -> list[str]:
    command = list(parent_policy_command(adapter, port))
    option = "--trajectory-route-umbrella-grasp-alignment-tasks"
    while option in command:
        index = command.index(option)
        del command[index:index + 2]
    return command + [
        option, "take_umbrella_out_of_umbrella_stand", "put_umbrella_in_umbrella_stand",
        "--trajectory-route-umbrella-attachment-retry",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 220", 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1240_rlbench_put_handle_retry_screen" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1240-put-handle-retry-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1240_put_handle_retry": {
        "selection_seed": SEED,
        "rgbd_handle_alignment": True,
        "observation_gated_retry": True,
        "maximum_retries": 1,
        "route_reranking": False,
        "terminal_policy_changed": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
