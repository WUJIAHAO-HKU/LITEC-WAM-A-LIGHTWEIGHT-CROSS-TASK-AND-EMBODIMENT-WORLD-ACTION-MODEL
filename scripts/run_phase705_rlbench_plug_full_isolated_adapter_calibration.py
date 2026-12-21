#!/usr/bin/env python3
"""Strict calibration of the selected full Plug-isolated low-rank adapter."""

from __future__ import annotations

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TASK = "plug_charger_in_power_supply"
runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase705-plug-full-isolated-adapter-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    "shared_backbone_frozen": True,
    "task_action_only": True,
    "task_action_trainable_parameters": 590848,
    "adapter_training_episode_indices": [0, 63],
    "adapter_selection_episode_indices": [64, 71],
    "selected_training_seed": 20260921,
    "calibration_episode_indices": [72, 75],
    "heldout_development_used": False,
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}


if __name__ == "__main__":
    runner.main()
