#!/usr/bin/env python3
"""Preserve the Put champion and route the endpoint expert only after recovery."""

from __future__ import annotations

from pathlib import Path

import run_phase1223_rlbench_put_full_contact_recovery_screen as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
ENDPOINT = ROOT / "results/phase1228b_rlbench_put_carry_endpoint_w64/endpoint_best.pt"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not ENDPOINT.is_file():
        raise FileNotFoundError(ENDPOINT)
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-carry-endpoint-expert", str(ENDPOINT),
        "--trajectory-route-put-carry-endpoint-min-remaining", "8",
        "--trajectory-route-put-carry-endpoint-max-remaining", "40",
        "--trajectory-route-put-carry-endpoint-max-correction", "0.080",
        "--trajectory-route-put-carry-endpoint-max-visual-z", "50.0",
        "--trajectory-route-put-carry-endpoint-require-recovery",
        "--trajectory-route-put-carry-endpoint-replace-legacy-terminal",
    ]


runner.policy_command = policy_command
runner.SEEDS = tuple(range(730064, 730072))
runner.OUT = ROOT / "results/phase1231_rlbench_put_recovery_isolated_endpoint_selection8"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1231-put-recovery-isolated-endpoint-selection8.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1231_put_recovery_isolated_endpoint": {
        "selection_episode_indices": [64, 71],
        "checkpoint": str(ENDPOINT),
        "parameter_count": 141895,
        "activation": "learned_contact_recovery_triggered_and_closed_gripper_carry",
        "ordinary_trajectory_policy": "exact_parent_champion_terminal_stack",
        "recovered_trajectory_policy": "endpoint_expert_replaces_legacy_terminal_corrections",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
