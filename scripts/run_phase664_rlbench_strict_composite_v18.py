#!/usr/bin/env python3
"""MT15 replay after accepted task-isolated CloseFridge PointRoute rescue."""

from __future__ import annotations

import json
from pathlib import Path

import run_phase665_rlbench_strict_composite_v13_anchorfix as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "close_fridge"
CHECKPOINT = ROOT / "results/phase661_rlbench_close_fridge_point_route/selected/route_best.pt"
DECISION = json.loads(
    (ROOT / "results/phase662_rlbench_close_fridge_point_route_selection/decision.json").read_text()
)
VARIANT = str(DECISION["selected_variant"])
CFG = DECISION["selected_config"]
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    config = ",".join(str(CFG[field]) for field in (
        "window", "threshold", "min_step", "horizon", "cooldown",
        "max_triggers", "limit_scale", "action_scale", "progress_max_advance",
    ))
    return parent_policy_command(adapter, port) + [
        "--keypose-route-task-checkpoint", f"{TASK}={CHECKPOINT}",
        "--keypose-route-task-config", f"{TASK}={config}",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase664-strict-composite-v18.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_fridge_point_route_stall_recovery": {
        "selection_decision": "results/phase662_rlbench_close_fridge_point_route_selection/decision.json",
        "checkpoint": str(CHECKPOINT), "variant": VARIANT, **CFG,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
