#!/usr/bin/env python3
"""Calibration gate for route-12-only CloseMicrowave rank-2 fallback."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PUT_DECISION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
PLUG_DECISION = ROOT / "results/phase631_rlbench_plug_route51_wiggle_calibration/decision.json"
put_accepted = json.loads(PUT_DECISION.read_text()).get("accepted", False)
plug_accepted = json.loads(PLUG_DECISION.read_text()).get("accepted", False)
if plug_accepted:
    import run_phase633_rlbench_strict_composite_v10 as base
elif put_accepted:
    import run_phase630_rlbench_strict_composite_v9 as base
else:
    import run_phase626_rlbench_strict_composite_v8 as base


TASK = "close_microwave"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-close-microwave-rank2-initial-route-indices", "12",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase634-close-microwave-route12-rank2-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_route_reliability_fallback": {
        "task": TASK,
        "top1_optimization_only_route_indices": [12],
        "fallback_rank": 2,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
