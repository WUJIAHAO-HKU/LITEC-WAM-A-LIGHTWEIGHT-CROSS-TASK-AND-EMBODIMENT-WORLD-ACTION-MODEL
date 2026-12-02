#!/usr/bin/env python3
"""Full MT15 development replay with Phase759-accepted recovery heads."""

from __future__ import annotations

import json

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
parent_policy_command = base.policy_command
DECISION = runner.ROOT / "results/phase759_rlbench_stagnation_recovery_selection/decision.json"
records = json.loads(DECISION.read_text())["decisions"]
accepted = {r["task"]: r["selected"] for r in records.values() if r.get("accepted") and r.get("selected")}
if not accepted:
    raise RuntimeError("Phase760 requires at least one Phase759-accepted task")


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_phase745_candidate.py")
    for task, selected in accepted.items():
        horizon = int(selected["horizon"])
        command += [
            "--keypose-route-task-checkpoint", f"{task}={selected['checkpoint']}",
            "--keypose-route-task-config", f"{task}=12,0.003,20,{horizon},8,8,1.0,1.0,0.15",
            "--hybrid-point-route-residual-task-weight", f"{task}={selected['residual_weight']}",
        ]
    command += ["--hybrid-point-route-residual-tasks", *accepted]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase760-strict-composite-v24.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase760_accepted_stagnation_recovery": {
        "decision": str(DECISION), "tasks": accepted,
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__": runner.main()
