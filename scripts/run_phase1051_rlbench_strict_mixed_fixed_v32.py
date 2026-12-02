#!/usr/bin/env python3
"""MT15 v32: robust Slide release plus no-loss OpenFridge arc branch."""

from __future__ import annotations

import run_phase1046_rlbench_strict_mixed_fixed_v31 as base


runner = base.runner
parent_policy_command = base.runner.policy_command
RIDGE = (
    runner.ROOT
    / "results/phase774_rlbench_open_fridge_grasp_ridge"
    / "open_fridge_grasp_ridge_broad.npz"
)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-observed-release-confirmations",
        "2",
        "--trajectory-route-observation-progress-forward-only-tasks",
        "slide_cabinet_open",
        "open_fridge",
        "--trajectory-route-open-fridge-grasp-ridge",
        str(RIDGE),
        "--trajectory-route-open-fridge-grasp-ridge-max-shift",
        "0.05",
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm",
        "0.0",
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override",
        "1.0",
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance",
        "0.045",
        "--trajectory-route-open-fridge-arc-extension",
        "0.010",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1051-strict-mixed-fixed-v32.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1051_composed_no_loss_branches": {
        "slide": {
            "paired_successes": 8,
            "paired_trials": 8,
            "independent_hard_seed_replications": 3,
            "independent_hard_seed_successes": 3,
            "required_consecutive_rgbd_release_confirmations": 2,
        },
        "open_fridge": {
            "paired_baseline_successes": 4,
            "paired_candidate_successes_expected": 5,
            "visual_progress": "forward-only",
            "ridge_maximum_xy_shift_m": 0.05,
            "terminal_arc_extension_m": 0.010,
        },
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not RIDGE.exists():
        raise FileNotFoundError(RIDGE)
    runner.main()
