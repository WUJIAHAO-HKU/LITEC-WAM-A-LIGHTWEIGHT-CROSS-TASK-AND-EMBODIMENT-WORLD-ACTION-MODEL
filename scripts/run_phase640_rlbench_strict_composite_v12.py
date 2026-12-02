#!/usr/bin/env python3
"""Full MT15 replay with all accepted sparse bits and ToiletSeatUp recovery."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
put = json.loads((ROOT / "results/phase628_rlbench_put_route28_settled_calibration/decision.json").read_text()).get("accepted", False)
plug = json.loads((ROOT / "results/phase631_rlbench_plug_route51_wiggle_calibration/decision.json").read_text()).get("accepted", False)
microwave = json.loads((ROOT / "results/phase634_rlbench_close_microwave_route12_rank2_calibration/decision.json").read_text()).get("accepted", False)
if microwave:
    import run_phase636_rlbench_strict_composite_v11 as base
elif plug:
    import run_phase633_rlbench_strict_composite_v10 as base
elif put:
    import run_phase630_rlbench_strict_composite_v9 as base
else:
    import run_phase626_rlbench_strict_composite_v8 as base


TASK = "toilet_seat_up"
CHECKPOINT = ROOT / "results/phase637_rlbench_toilet_up_observation_progress/selected/route_best.pt"
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", "3",
        "--trajectory-route-observation-progress-checkpoint", str(CHECKPOINT),
        "--trajectory-route-observation-progress-tasks", TASK,
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        "--trajectory-route-observation-progress-cursor-stall-window", "28",
        "--trajectory-route-observation-progress-stall-min-step", "74",
        "--trajectory-route-observation-progress-incomplete-threshold", "0.98",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase640-strict-composite-v12.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "toilet_up_observation_progress_recovery": {
        "selection_decision": (
            "results/phase638_rlbench_toilet_up_progress_recovery_calibration/decision.json"
        ),
        "checkpoint": str(CHECKPOINT),
        "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 74,
        "cursor_stall_window": 28,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
    "non_toilet_up_policy_changed": False,
}


if __name__ == "__main__":
    runner.main()
