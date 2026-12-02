#!/usr/bin/env python3
"""Episode30 probe with early coupled side entry before cursor-58 collision."""

from __future__ import annotations

import run_phase1025_rlbench_slide30_full_gate_probe as base

runner = base.runner
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-pose-gated-side-entry-lead-frames", "34",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1026-slide30-early-coupled-entry.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1026_slide30_early_coupled_entry": {
        "task": "slide_cabinet_open", "seed": 730079,
        "forced_train_route": 30, "side_entry_lead_frames": 34,
        "side_entry_staged": False,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}

if __name__ == "__main__":
    runner.main()
