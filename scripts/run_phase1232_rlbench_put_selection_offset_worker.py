#!/usr/bin/env python3
"""One fixed Put selection-seed rollout for a bounded terminal XY residual."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase822_rlbench_put_selection_baseline as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEED = int(os.environ["EIWAM_PUT_SEED"])
DX = float(os.environ["EIWAM_PUT_DX"])
DY = float(os.environ["EIWAM_PUT_DY"])
LABEL = os.environ["EIWAM_PUT_LABEL"]

runner = base.runner
parent_policy_command = base.runner.policy_command
parent_evaluation_shell = base.runner.evaluation_shell


def policy_command(adapter: Path, port: int) -> list[str]:
    command = list(parent_policy_command(adapter, port))
    option = "--trajectory-route-put-grasp-transform-compensation"
    while option in command:
        index = command.index(option)
        del command[index:index + 4]
    return command + [
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-position-tolerance", "0.002",
        option, f"{DX:.6f}", f"{DY:.6f}", "0.000000",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    # Every historical Put success terminated by step 122.  A 160-step cap
    # preserves that margin while avoiding 240 redundant terminal dwell calls
    # for a failed residual during this development-only outcome collection.
    command = parent_evaluation_shell(task, seed, port, display, shard)
    return command.replace("--max-steps 400", "--max-steps 160", 1)


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1232_rlbench_put_selection_xy_grid" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1232-put-selection-offset-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1232_put_terminal_xy_residual": {
        "selection_seed": SEED,
        "terminal_xy_residual_m": [DX, DY],
        "maximum_norm_m": float((DX * DX + DY * DY) ** 0.5),
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
