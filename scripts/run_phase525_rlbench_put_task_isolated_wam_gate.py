#!/usr/bin/env python3
"""Calibration gate for the task-isolated put-umbrella action adapter."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TASK = "put_umbrella_in_umbrella_stand"

runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase525-put-task-isolated-wam-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": False,
    "task_isolated_action_adapter": True,
    "adapter_train_episode_indices": [0, 63],
    "adapter_selection_episode_indices": [64, 71],
    "closed_loop_calibration_seeds": list(range(730072, 730076)),
    "heldout_development_gate_seeds": list(range(730076, 730080)),
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
