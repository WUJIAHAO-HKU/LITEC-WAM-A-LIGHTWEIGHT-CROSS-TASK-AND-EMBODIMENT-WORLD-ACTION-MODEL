#!/usr/bin/env python3
"""One failed selection seed for the Plug learned terminal action head."""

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
        "--trajectory-route-plug-dualview-action-head",
        "--trajectory-route-plug-dualview-action-stall-steps",
        "4",
        "--trajectory-route-plug-dualview-action-max-steps",
        "32",
        "--trajectory-route-plug-dualview-action-weight",
        "1.0",
        "--trajectory-route-plug-dualview-action-max-step",
        "0.012",
        "--trajectory-route-plug-dualview-release-threshold",
        "0.50",
        "--trajectory-route-plug-dualview-max-block-steps",
        "8",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1109-plug-world-action-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1109_plug_world_action_screen": {
        "task": TASK,
        "expert": str(EXPERT),
        "expert_active_parameters": 346143,
        "future_delta_head": True,
        "phase_event_head": True,
        "release_event_head": True,
        "inverse_action_head": True,
        "action_stall_steps": 4,
        "maximum_learned_action_steps": 32,
        "maximum_action_translation_m": 0.012,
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
