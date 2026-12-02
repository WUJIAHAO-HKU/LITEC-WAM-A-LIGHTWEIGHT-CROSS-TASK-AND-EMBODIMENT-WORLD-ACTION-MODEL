#!/usr/bin/env python3
"""Capture train-normalized visual/action OOD metrics on failed Put seed 79."""

from __future__ import annotations

import run_phase1090_rlbench_put_dualview_delta_seed79 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1094-put-dualview-ood-seed79.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1094_runtime_ood_diagnostic": {
        "task": base.base.TASK,
        "seed": 730079,
        "diagnostic": "phase1088_normalized_visual_and_action_absolute_z",
        "policy_change": False,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not base.base.EXPERT.exists():
        raise FileNotFoundError(base.base.EXPERT)
    runner.main()
