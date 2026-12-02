#!/usr/bin/env python3
"""Full MT15 reproduction of the accepted Put endpoint policy with robust I/O timeout."""

from __future__ import annotations

import run_phase919_rlbench_strict_composite_v29_endpoint_rank0 as base


runner = base.runner
parent_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    command = parent_evaluation_shell(task, seed, port, display, shard)
    old = "--environment-step-timeout-seconds 60"
    new = "--environment-step-timeout-seconds 120"
    if old not in command:
        raise RuntimeError("expected 60-second evaluator timeout in parent command")
    return command.replace(old, new, 1)


runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase978-strict-composite-v30-endpoint-timeout120.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase978_infrastructure_robust_reproduction": {
        "policy_identical_to_phase919": True,
        "environment_step_timeout_seconds": 120,
        "phase913_environment_step_timeout_seconds": 60,
        "policy_behavior_changed": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
