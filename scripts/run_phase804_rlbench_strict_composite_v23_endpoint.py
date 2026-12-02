#!/usr/bin/env python3
"""MT15 replay with the accepted task-isolated Put endpoint adapter."""

from __future__ import annotations

from pathlib import Path

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
parent_policy_command = base.policy_command
ENDPOINT_ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase802_rlbench_put_endpoint_adapter/put_endpoint_adapter.npz"
)
DECISION = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/phase803_rlbench_put_statebank/decision.json"
)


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
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        "take_umbrella_out_of_umbrella_stand",
        "put_umbrella_in_umbrella_stand",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815", "-0.028306", "-0.073352",
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-visual-insertion-depth", "0.012",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance", "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-body-rank1-translation-threshold", "0.06",
        "--trajectory-route-put-body-rank2-axis-threshold", "0.01",
        "--trajectory-route-put-body-rank2-translation-threshold", "0.06",
        "--trajectory-route-put-post-release-retry",
        "--trajectory-route-put-grasp-yaw-alignment",
        "--trajectory-route-put-body-attachment-retry",
        "--trajectory-route-put-endpoint-adapter", str(ENDPOINT_ADAPTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase804-strict-composite-v23-endpoint.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_put_rotation_equivariant_endpoint_adapter": {
        "artifact": str(ENDPOINT_ADAPTER),
        "selection_decision": str(DECISION),
        "adapter_parameter_count": 216,
        "paired_development_successes": 2,
        "paired_development_trials": 8,
        "activation": "put_task_and_ordinary_handle_detector_missing",
        "contact_dwell_scope": "put_only_via_preclose_gate",
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not ENDPOINT_ADAPTER.exists():
        raise FileNotFoundError(ENDPOINT_ADAPTER)
    runner.main()
