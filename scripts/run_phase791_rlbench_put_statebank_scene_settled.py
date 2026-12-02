#!/usr/bin/env python3
"""Scene-routed, settled-release EI-WAM candidate on fixed PutUmbrella states."""

from __future__ import annotations

import run_phase788_rlbench_put_statebank_baseline as baseline


runner = baseline.runner
parent_policy_command = baseline.base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    task_option = "--trajectory-route-umbrella-grasp-alignment-tasks"
    if task_option in command:
        start = command.index(task_option)
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        del command[start:end]
    return command + [
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        "put_umbrella_in_umbrella_stand",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance", "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-scene-route-alignment",
        "--trajectory-route-put-scene-route-centre-weight", "0.25",
        "--trajectory-route-put-scene-route-axis-weight", "1.0",
        "--trajectory-route-put-scene-route-target-weight", "8.0",
        "--trajectory-route-put-grasp-yaw-alignment",
        "--trajectory-route-put-post-release-retry",
        "--trajectory-route-put-release-settled-pose-fallback",
        "--trajectory-route-wam-residual-tasks",
        "put_umbrella_in_umbrella_stand",
        "--trajectory-route-wam-residual-weight", "0.10",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase791-put-statebank-scene-settled.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase791_scene_conditioned_settled_release": {
        "state_bank": str(baseline.STATE_BANK),
        "scene_route_weights": {"centre": 0.25, "axis": 1.0, "target": 8.0},
        "route_wam_residual_weight": 0.10,
        "route_and_adapter_episode_indices": [0, 63],
        "scene_route_weight_selection_episode_indices": [64, 71],
        "development_episode_indices": [72, 79],
        "paired_task_max_steps": 160,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
