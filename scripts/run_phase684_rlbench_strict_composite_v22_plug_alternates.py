#!/usr/bin/env python3
"""MT15 replay after a strictly accepted Plug alternate-route gate."""

from __future__ import annotations

import run_phase681_rlbench_strict_composite_v21 as base


runner = base.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase684-strict-composite-v22-plug-alternates.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase684_replay": {
        "requires_strict_phase682_683_acceptance": True,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
