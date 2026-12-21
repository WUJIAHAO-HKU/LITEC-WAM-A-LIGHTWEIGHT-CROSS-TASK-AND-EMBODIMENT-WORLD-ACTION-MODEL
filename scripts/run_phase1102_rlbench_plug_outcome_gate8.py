#!/usr/bin/env python3
"""Gate the selection-trained PlugCharger route-outcome scorer on seeds 72--79."""

from __future__ import annotations

from pathlib import Path

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


TASK = "plug_charger_in_power_supply"
SCORER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase1101_rlbench_plug_route_outcome_scorer/route_outcome_best.pt"
)
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-outcome-checkpoint",
        str(SCORER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1102-plug-outcome-gate8.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1102_plug_selection_trained_outcome_gate": {
        "task": TASK,
        "scorer": str(SCORER),
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "official_validation_episode_indices": [80, 89],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not SCORER.is_file():
        raise FileNotFoundError(SCORER)
    runner.main()
