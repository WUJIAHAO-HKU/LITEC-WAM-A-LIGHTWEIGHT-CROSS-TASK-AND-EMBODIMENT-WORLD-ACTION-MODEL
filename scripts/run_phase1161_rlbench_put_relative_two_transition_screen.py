#!/usr/bin/env python3
"""Fixed-state PutUmbrella screen with one grasp and one release residual pulse."""

from __future__ import annotations

from pathlib import Path

import run_phase1157_rlbench_put_fixed_selection_baseline as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = base.runner.policy_command
EXPERT = Path(
    "results/phase1159_rlbench_put_route_relative_residual/seed_20260975/"
    "expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-relative-residual-expert", str(EXPERT.resolve()),
        "--trajectory-route-put-relative-residual-max-steps", "2",
        "--trajectory-route-put-relative-residual-weight", "0.5",
        "--trajectory-route-put-relative-residual-max-step", "0.012",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1161-put-relative-two-transition-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1161_put_route_relative_two_transition_screen": {
        "screen_seed": 730064,
        "paired_fixed_baseline_success": False,
        "grasp_only_screen_success": False,
        "grasp_only_screen_reached_carry": True,
        "expert_parameter_count": 341195,
        "maximum_transition_pulses": 2,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not EXPERT.exists():
        raise FileNotFoundError(EXPERT)
    runner.main()
