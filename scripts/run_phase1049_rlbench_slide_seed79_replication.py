#!/usr/bin/env python3
"""Independent fixed-state replication of the hard Slide seed79 branch."""

from __future__ import annotations

import run_phase1048_rlbench_slide_confirmed_release_gate as base


runner = base.runner
runner.SEEDS = (730079,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1049-slide-seed79-replication.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1049_independent_replication": {
        "task": "slide_cabinet_open",
        "seed": 730079,
        "purpose": "measure residual simulator nondeterminism before MT15 integration",
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
