#!/usr/bin/env python3
"""Correctly reproduce the accepted OpenFridge progress gate in MT15 replay."""

from __future__ import annotations

import run_phase644_rlbench_strict_composite_v13 as base


SLIDE = "slide_cabinet_open"
FRIDGE = "open_fridge"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    # Phase642's accepted gate used observation anchoring for OpenFridge.  The
    # first full integration accidentally overrode anchor_tasks with Slide only.
    # The final repeated argparse option restores the exact accepted behavior
    # while leaving all other tasks unchanged.
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-observation-progress-anchor-tasks", SLIDE, FRIDGE,
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase665-strict-composite-v13-anchorfix.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "open_fridge_anchor_integration_fix": {
        "anchor_tasks": [SLIDE, FRIDGE],
        "reproduces_accepted_phase642_gate": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
