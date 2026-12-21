#!/usr/bin/env python3
"""Fresh MT15 v23 rerun with Put-only contact dwell semantics."""

from __future__ import annotations

import run_phase804_rlbench_strict_composite_v23_endpoint as base


runner = base.runner
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase808-strict-composite-v23-tasklocal-clean.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase808_tasklocal_clean_rerun": {
        "predecessor_output": (
            "results/phase805_rlbench_strict_composite_v23_endpoint_clean"
        ),
        "predecessor_rejected_reason": (
            "global contact dwell stalled gripperless close_microwave routes"
        ),
        "global_contact_dwells_enabled": False,
        "put_contact_dwell_via_preclose_gate": True,
        "predecessor_rollouts_reused": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
