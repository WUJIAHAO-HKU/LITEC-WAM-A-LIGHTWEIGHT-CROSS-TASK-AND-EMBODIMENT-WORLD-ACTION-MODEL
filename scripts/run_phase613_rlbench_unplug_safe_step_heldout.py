#!/usr/bin/env python3
"""Held-out development gate for the Phase612 Unplug safe step."""

from __future__ import annotations

import run_phase612_rlbench_unplug_safe_step_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase613-unplug-safe-step-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "unplug_safe_step": {
        **runner.POLICY_METADATA_EXTRA["unplug_safe_step"],
        "heldout_development_used": True,
    },
}


if __name__ == "__main__":
    runner.main()
