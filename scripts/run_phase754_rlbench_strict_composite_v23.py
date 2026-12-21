#!/usr/bin/env python3
"""Full MT15 development replay with Phase753-accepted isolated heads."""

from __future__ import annotations

import json

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
parent_policy_command = base.policy_command
DECISION = (
    runner.ROOT / "results/phase753_rlbench_high_precision_heldout_selection/decision.json"
)
records = json.loads(DECISION.read_text())["decisions"]
accepted = {
    record["task"]: record["selected"]
    for record in records.values()
    if record.get("accepted") and record.get("selected") is not None
}
if not accepted:
    raise RuntimeError("Phase754 requires at least one Phase753-accepted task")


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase745_candidate.py")
    for task, selected in accepted.items():
        horizon = int(selected["horizon"])
        command += [
            "--keypose-route-task-checkpoint", f"{task}={selected['checkpoint']}",
            "--keypose-route-task-config",
            f"{task}=2,1.0,12,{horizon},0,{32 // horizon},1.0,1.0,0.15",
        ]
    command += [
        "--hybrid-point-route-residual-tasks", *accepted,
        "--hybrid-point-route-residual-weight", "0.25",
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase754-strict-composite-v23.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase754_accepted_high_precision_heads": {
        "decision": str(DECISION),
        "tasks": accepted,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
