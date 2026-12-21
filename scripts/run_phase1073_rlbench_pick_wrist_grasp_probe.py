#!/usr/bin/env python3
"""Probe wrist-RGB-D-aligned PickAndLift grasp geometry."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = ("pick_and_lift",)
runner.SEEDS = (730079,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-pick-wrist-grasp-alignment",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1073-pick-wrist-grasp-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1073_pick_wrist_grasp_alignment": {
        "development_seed": 730079,
        "retrieval_view": "front RGB",
        "contact_alignment_view": "initial wrist RGB-D",
        "contact_offset_fit": "median of 57 valid train-only wrist RGB-D demonstrations",
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
