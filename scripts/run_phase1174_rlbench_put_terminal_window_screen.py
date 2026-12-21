#!/usr/bin/env python3
"""Screen repeated sparse residual control in PutUmbrella's terminal carry window."""

from __future__ import annotations

from pathlib import Path

import run_phase1157_rlbench_put_fixed_selection_baseline as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = runner.policy_command
EXPERT = Path(
    "results/phase1159_rlbench_put_route_relative_residual/seed_20260975/expert_best.pt"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-relative-residual-expert", str(EXPERT.resolve()),
        "--trajectory-route-put-relative-residual-max-steps", "12",
        "--trajectory-route-put-relative-terminal-window", "32",
        "--trajectory-route-put-relative-residual-weight", "0.5",
        "--trajectory-route-put-relative-residual-max-step", "0.012",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1174-put-terminal-window-screen.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1174_put_terminal_window_screen": {
        "screen_seed": 730064,
        "paired_fixed_baseline_success": False,
        "expert_parameter_count": 341195,
        "terminal_window_route_frames": 32,
        "maximum_residual_pulses": 12,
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
