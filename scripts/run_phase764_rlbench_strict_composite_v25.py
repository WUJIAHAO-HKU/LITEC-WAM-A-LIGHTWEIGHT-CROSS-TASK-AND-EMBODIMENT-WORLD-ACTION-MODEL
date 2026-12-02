#!/usr/bin/env python3
"""Full MT15 replay after accepted OpenFridge de-anchoring."""

from __future__ import annotations

import json

from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
prior = json.loads((ROOT / "results/phase759_rlbench_stagnation_recovery_selection/decision.json").read_text())
if any(record["accepted"] for record in prior["decisions"].values()):
    import run_phase760_rlbench_strict_composite_v24 as base
else:
    import run_phase714_rlbench_strict_composite_v22 as base

decision = json.loads((ROOT / "results/phase763_rlbench_open_fridge_deanchor_selection/decision.json").read_text())
if not decision["accepted"] or decision["selected"] is None:
    raise RuntimeError("Phase764 requires accepted Phase763 OpenFridge de-anchoring")
variant = decision["selected"]["variant"]
configs = {
    "exact": {"candidates": 3, "window": 28, "min_step": 75, "threshold": 0.98},
    "fast": {"candidates": 5, "window": 12, "min_step": 50, "threshold": 1.0},
}
config = configs[variant]
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-max-candidates", str(config["candidates"]),
        "--trajectory-route-observation-progress-anchor-tasks", "slide_cabinet_open", "close_fridge",
        "--trajectory-route-observation-progress-cursor-stall-window", str(config["window"]),
        "--trajectory-route-observation-progress-task-stall-min-step", f"open_fridge={config['min_step']}",
        "--trajectory-route-observation-progress-task-incomplete-threshold", f"open_fridge={config['threshold']}",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase764-strict-composite-v25.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase764_open_fridge_deanchoring": {
        "decision": str(ROOT / "results/phase763_rlbench_open_fridge_deanchor_selection/decision.json"),
        "variant": variant, **config,
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__": runner.main()
