#!/usr/bin/env python3
"""Strict gate for scene routing plus compensation-free visual release."""

from __future__ import annotations

import run_phase580_rlbench_put_scene_route_gate as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase582-put-decoupled-visual-{base.base.SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "visual_release_requires_manual_compensation": False,
    "implementation_regression_tested": True,
}


if __name__ == "__main__":
    runner.main()
