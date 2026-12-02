#!/usr/bin/env python3
"""Screen the selected sparse carry-state endpoint expert on Put seed 68."""

from __future__ import annotations

from pathlib import Path

import run_phase1227_rlbench_put_matched_endpoint_gate_fix as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
ENDPOINT = ROOT / "results/phase1228b_rlbench_put_carry_endpoint_w64/endpoint_best.pt"
runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    if not ENDPOINT.is_file():
        raise FileNotFoundError(ENDPOINT)
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-carry-endpoint-expert", str(ENDPOINT),
        "--trajectory-route-put-carry-endpoint-min-remaining", "8",
        "--trajectory-route-put-carry-endpoint-max-remaining", "40",
        "--trajectory-route-put-carry-endpoint-max-correction", "0.080",
        "--trajectory-route-put-carry-endpoint-max-visual-z", "50.0",
    ]


runner.policy_command = policy_command
runner.SEEDS = (730068,)
runner.OUT = ROOT / "results/phase1229_rlbench_put_carry_endpoint_screen"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1229-put-carry-endpoint-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1229_put_carry_endpoint_screen": {
        "selection_episode_index": 68,
        "checkpoint": str(ENDPOINT),
        "parameter_count": 141895,
        "train_episode_indices": [0, 55],
        "offline_holdout_episode_indices": [56, 63],
        "best_holdout_mean_endpoint_error_m": 0.020532557740807533,
        "activation_remaining_frames": [8, 40],
        "maximum_endpoint_correction_m": 0.080,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
