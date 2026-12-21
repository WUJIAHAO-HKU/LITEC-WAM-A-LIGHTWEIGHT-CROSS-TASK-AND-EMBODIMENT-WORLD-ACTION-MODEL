#!/usr/bin/env python3
"""One-seed screen for a policy-visible OpenFridge mid-pull tangent recovery."""

from __future__ import annotations

import run_phase981_rlbench_open_fridge_arc10mm_gate as base


runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = (730073,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-visual-tangent-recovery",
        "--trajectory-route-open-fridge-visual-tangent-step", "0.006",
        "--trajectory-route-open-fridge-visual-tangent-steps", "16",
        "--trajectory-route-open-fridge-visual-tangent-min-progress", "0.50",
    ]


runner.policy_command = policy_command
runner.OUT = runner.ROOT / "results/phase1202_rlbench_open_fridge_midstall_tangent_screen"
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1202-open-fridge-midstall-tangent-screen.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1202_open_fridge_midstall_tangent_screen": {
        "screen_seed": 730073,
        "activation": "one post-contact observation-progress stall",
        "live_rgbd_tangent_step_m": 0.006,
        "maximum_recovery_steps": 16,
        "minimum_latched_progress": 0.50,
        "maximum_train_episode_index": 63,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
