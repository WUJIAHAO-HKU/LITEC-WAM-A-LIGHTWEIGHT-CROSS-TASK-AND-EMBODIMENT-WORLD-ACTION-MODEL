#!/usr/bin/env python3
"""MT15 replay after an accepted SlideCabinetOpen task-isolated action head."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TOILET_ACCEPTED = json.loads(
    (ROOT / "results/phase654_rlbench_toilet_up_point_route_selection/decision.json").read_text()
).get("accepted", False)
PUT_ACCEPTED = json.loads(
    (ROOT / "results/phase650_rlbench_put_point_route_phase_selection/decision.json").read_text()
).get("accepted", False)
PLUG_ACCEPTED = json.loads(
    (ROOT / "results/phase646_rlbench_plug_point_route_recovery_calibration/decision.json").read_text()
).get("accepted", False)
OPEN_ACCEPTED = json.loads(
    (ROOT / "results/phase642_rlbench_open_fridge_progress_recovery_calibration/decision.json").read_text()
).get("accepted", False)
if TOILET_ACCEPTED:
    import run_phase656_rlbench_strict_composite_v16 as base
elif PUT_ACCEPTED:
    import run_phase652_rlbench_strict_composite_v15 as base
elif PLUG_ACCEPTED:
    import run_phase648_rlbench_strict_composite_v14 as base
elif OPEN_ACCEPTED:
    import run_phase644_rlbench_strict_composite_v13 as base
else:
    import run_phase636_rlbench_strict_composite_v11 as base


TASK = "slide_cabinet_open"
CHECKPOINT = ROOT / "results/phase657_rlbench_slide_point_route/selected/route_best.pt"
DECISION = json.loads(
    (ROOT / "results/phase658_rlbench_slide_point_route_selection/decision.json").read_text()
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
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase660-strict-composite-v17.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_point_route_correction": {
        "selection_decision": "results/phase658_rlbench_slide_point_route_selection/decision.json",
        "checkpoint": str(CHECKPOINT), "variant": VARIANT, **CFG,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
