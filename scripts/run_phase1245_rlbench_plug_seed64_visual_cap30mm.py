#!/usr/bin/env python3
"""Diagnose Plug terminal visual servo with the admissible 30 mm offset cap.

This is a single, pre-declared offline-selection episode (index 64).  It changes
only the task-local observation-driven terminal visual-servo travel bound from
15 mm to 30 mm; the shared EI-WAM body and embodiment adapter stay frozen.
"""

from __future__ import annotations

import run_phase843_rlbench_plug_selection_fixed_visual_release as base


runner = base.runner
parent_policy_command = base.policy_command
runner.SEEDS = (730064,)


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-terminal-max-total",
        "0.03",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1245-plug-seed64-visual-cap30mm.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1245_visual_cap30mm_diagnostic": {
        "episode_indices": [64, 64],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase843_non_accumulating_visual_release",
        "only_change": "terminal visual-servo total translation cap 0.015m -> 0.030m",
        "motivation": "observed initial residual 0.02213m exceeded the old 0.015m cap",
        "maximum_step_m": 0.012,
        "maximum_total_offset_m": 0.03,
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
