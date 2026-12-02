#!/usr/bin/env python3
"""Fixed-state causal probe of RGB-D-gated deferred Slide release."""

from __future__ import annotations

import run_phase995_rlbench_slide52_rank2_margin10_release80_probe as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase996-slide52-rank2-deferred-release-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase996_slide_rank2_deferred_release_probe": {
        "task": base.TASK,
        "seed": 730079,
        "selected_train_route": 56,
        "terminal_pull_extension_m": 0.010,
        "rgbd_release_displacement_threshold_m": 0.080,
        "defer_demonstrated_release_until_threshold": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
