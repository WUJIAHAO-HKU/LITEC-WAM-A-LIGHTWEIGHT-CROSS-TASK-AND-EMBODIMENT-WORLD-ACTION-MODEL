#!/usr/bin/env python3
"""Full MT15 replay with accepted Put and route-51 Plug reliability bits."""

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


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-wiggle", "0.001",
        "--trajectory-route-plug-insertion-wiggle-2d",
        "--trajectory-route-plug-contact-margin-route-indices", "51",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase633-strict-composite-v10.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_route_reliability_recovery": {
        "task": "plug_charger_in_power_supply",
        "optimization_only_route_indices": [51],
        "two_axis_socket_face_search_metres": 0.001,
        "selection_decision": (
            "results/phase631_rlbench_plug_route51_wiggle_calibration/decision.json"
        ),
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "non_plug_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
