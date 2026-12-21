#!/usr/bin/env python3
"""Train-only Put geometry-KNN endpoint on selection episodes 64--71."""

from __future__ import annotations

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-put-geometry-knn-endpoint",
        "--trajectory-route-put-geometry-knn-neighbors",
        "1",
    ]


runner.TASKS = ("put_umbrella_in_umbrella_stand",)
runner.SEEDS = tuple(range(730064, 730072))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase823-put-selection-geometry-knn.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase823_put_geometry_knn": {
        "episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "neighbors": 1,
        "valid_training_episodes": 38,
        "trainonly_loo_xy_median_baseline_m": 0.021741658449172974,
        "trainonly_loo_xy_median_candidate_m": 0.01494613103568554,
        "trainonly_loo_xy_p75_baseline_m": 0.030499215237796307,
        "trainonly_loo_xy_p75_candidate_m": 0.019764885772019625,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
