#!/usr/bin/env python3
"""Calibration gate for route-51-only Plug two-axis seating recovery."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PUT_DECISION = ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json"
put_accepted = json.loads(PUT_DECISION.read_text()).get("accepted", False)
if put_accepted:
    import run_phase630_rlbench_strict_composite_v9 as base
else:
    import run_phase626_rlbench_strict_composite_v8 as base


TASK = "plug_charger_in_power_supply"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-wiggle", "0.001",
        "--trajectory-route-plug-insertion-wiggle-2d",
        "--trajectory-route-plug-contact-margin-route-indices", "51",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = tuple(range(730072, 730076))
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase631-plug-route51-wiggle-calibration.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_route_reliability_recovery": {
        "task": TASK,
        "optimization_only_route_indices": [51],
        "two_axis_socket_face_search_metres": 0.001,
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
