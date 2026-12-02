#!/usr/bin/env python3
"""Learned smooth terminal-route residual before Plug socket contact."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


TASK = "plug_charger_in_power_supply"
EXPERT = (
    base.runner.ROOT
    / "results/phase1108_rlbench_plug_world_action_expert"
    / "seed_20260961/expert_best.pt"
)
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730064,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-dualview-delta-expert",
        str(EXPERT),
        "--trajectory-route-plug-dualview-precontact-planner",
        "--trajectory-route-plug-dualview-candidate-offset",
        "0.0025",
        "--trajectory-route-plug-dualview-release-threshold",
        "0.50",
        "--trajectory-route-plug-dualview-max-block-steps",
        "8",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1111-plug-precontact-world-planner.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1111_plug_precontact_world_planner": {
        "task": TASK,
        "expert": str(EXPERT),
        "expert_active_parameters": 346143,
        "planning": "one learned-ranked smooth socket-frame terminal residual",
        "candidate_max_norm_m": 0.01582,
        "candidate_frame": "socket lateral, vertical, and insertion axes",
        "selection_seed": 730064,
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
    runner.main()
