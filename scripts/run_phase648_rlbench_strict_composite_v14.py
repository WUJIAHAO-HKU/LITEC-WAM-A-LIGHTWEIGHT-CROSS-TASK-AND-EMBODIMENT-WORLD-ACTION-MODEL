#!/usr/bin/env python3
"""Full MT15 replay with every accepted progress head plus Plug PointRoute recovery."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OPEN_ACCEPTED = json.loads(
    (ROOT / "results/phase642_rlbench_open_fridge_progress_recovery_calibration/decision.json").read_text()
).get("accepted", False)
if OPEN_ACCEPTED:
    import run_phase644_rlbench_strict_composite_v13 as base
else:
    import run_phase636_rlbench_strict_composite_v11 as base


TASK = "plug_charger_in_power_supply"
CHECKPOINT = ROOT / "results/phase645_rlbench_plug_point_route/selected/route_best.pt"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--keypose-route-checkpoint", str(CHECKPOINT),
        "--keypose-route-tasks", TASK,
        "--keypose-route-window", "12",
        "--keypose-route-threshold", "0.0081",
        "--keypose-route-min-step", "77",
        "--keypose-route-horizon", "4",
        "--keypose-route-cooldown", "20",
        "--keypose-route-max-triggers", "3",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase648-strict-composite-v14.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "plug_point_route_stagnation_recovery": {
        "selection_decision": (
            "results/phase646_rlbench_plug_point_route_recovery_calibration/decision.json"
        ),
        "checkpoint": str(CHECKPOINT),
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
