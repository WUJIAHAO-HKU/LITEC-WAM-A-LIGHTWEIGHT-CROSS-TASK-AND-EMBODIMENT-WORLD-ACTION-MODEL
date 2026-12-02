#!/usr/bin/env python3
"""One-seed selection screen for the learned Plug dual-view release gate."""

from __future__ import annotations

import run_phase913_rlbench_strict_composite_v28_put_sparse_body as base


TASK = "plug_charger_in_power_supply"
EXPERT = (
    base.runner.ROOT
    / "results/phase1103_rlbench_plug_dualview_delta_expert"
    / "seed_20260951/expert_best.pt"
)

runner = base.runner
runner.TASKS = (TASK,)
# This is a previously failed model-selection seed.  Closed-loop gate 72--79
# and official validation 80--89 remain untouched.
runner.SEEDS = (730064,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-dualview-delta-expert",
        str(EXPERT),
        "--trajectory-route-plug-dualview-release-threshold",
        "0.50",
        "--trajectory-route-plug-dualview-max-block-steps",
        "8",
        "--trajectory-route-plug-dualview-candidate-planner",
        "--trajectory-route-plug-dualview-candidate-stall-steps",
        "4",
        "--trajectory-route-plug-dualview-candidate-hold-steps",
        "8",
        "--trajectory-route-plug-dualview-candidate-offset",
        "0.0025",
        "--trajectory-route-plug-insertion-search",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1104-plug-dualview-release-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1104_plug_dualview_release_screen": {
        "task": TASK,
        "expert": str(EXPERT),
        "expert_active_parameters": 345688,
        "release_probability_threshold": 0.50,
        "maximum_release_block_steps": 8,
        "candidate_planner": "learned_ranked_symmetric_socket_plane",
        "candidate_stall_steps": 4,
        "candidate_hold_steps": 8,
        "candidate_base_offset_m": 0.0025,
        "candidate_max_offset_m": 0.015,
        "candidate_execution": "bounded_retract_reinsert",
        "selection_seed": 730064,
        "selection_seed_was_parent_failure": True,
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
