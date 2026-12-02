#!/usr/bin/env python3
"""Full MT15 gate for a learned WAM with one-step, cadence-aligned execution."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1425-frame1-pure-wam-mt15-gate.v1"
original_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = original_policy_command(adapter, port)
    index = command.index("--chunk-exec-steps")
    command[index + 1] = "1"
    return command


runner.policy_command = policy_command
runner.POLICY_METADATA_EXTRA = {
    "chunk_exec_steps": 1,
    "temporal_cadence_alignment": "training frame_interval=1; one action per simulator step",
    "trajectory_route_enabled": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
    "official_validation_used": False,
    "sealed_test_used": False,
}


if __name__ == "__main__":
    runner.main()
