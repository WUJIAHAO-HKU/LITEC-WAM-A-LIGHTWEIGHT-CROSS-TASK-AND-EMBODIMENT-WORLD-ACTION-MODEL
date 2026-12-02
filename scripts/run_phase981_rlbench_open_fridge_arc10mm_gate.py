#!/usr/bin/env python3
"""Fixed-state development gate for the 10 mm OpenFridge terminal arc margin."""

from __future__ import annotations

import run_phase975_rlbench_open_fridge_forward_ridge_gate as base


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-arc-extension",
        "0.010",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase981-open-fridge-arc10mm-gate.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase981_open_fridge_terminal_margin_gate": {
        "terminal_arc_extension_m": 0.010,
        "extension_basis": "selected train-only trajectory circle fit",
        "maximum_train_episode_index": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
