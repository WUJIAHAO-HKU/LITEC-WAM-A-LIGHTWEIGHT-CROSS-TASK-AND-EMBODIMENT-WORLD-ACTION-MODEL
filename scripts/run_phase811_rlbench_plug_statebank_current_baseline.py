#!/usr/bin/env python3
"""Same-source current Plug baseline for the Phase810 paired comparison."""

from __future__ import annotations

import run_phase790_rlbench_plug_statebank_baseline as base


runner = base.runner
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase811-plug-statebank-current-baseline.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase811_same_source_baseline": {
        "comparison_candidate": "phase810 grasp-yaw adapter",
        "development_episode_indices": [72, 79],
        "maximum_train_route_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
