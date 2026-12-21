#!/usr/bin/env python3
"""Probe a small train-trajectory arc margin on the near-threshold OpenFridge case."""

from __future__ import annotations

import run_phase975_rlbench_open_fridge_forward_ridge_gate as base


runner = base.runner
runner.SEEDS = (730076,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-arc-extension",
        "0.010",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase979-open-fridge-arc10mm-seed76.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase979_open_fridge_terminal_margin_probe": {
        "task": "open_fridge",
        "seed": 730076,
        "terminal_arc_extension_m": 0.010,
        "extension_basis": "selected train-only trajectory circle fit",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
