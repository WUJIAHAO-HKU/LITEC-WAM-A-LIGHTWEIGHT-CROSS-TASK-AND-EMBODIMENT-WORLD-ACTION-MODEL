#!/usr/bin/env python3
"""Closed-loop development gate for the selected Plug contact-servo variant."""

from __future__ import annotations

import os

import run_phase1304_rlbench_plug_contact_servo_selection as base


runner = base.runner
runner.SEEDS = tuple(range(730072, 730080))
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1306-plug-contact-servo-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1306_learned_contact_servo_gate": {
        "variant": base.VARIANT,
        "checkpoint": base.CONTACT_SERVO,
        "episode_indices": [72, 79],
        "selection_decision": (
            "/root/blockdata1/eiwam_rlbench_results/"
            "phase1304b_1305b_contact_servo_selection_decision.json"
        ),
        "maximum_training_episode_index": 63,
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
