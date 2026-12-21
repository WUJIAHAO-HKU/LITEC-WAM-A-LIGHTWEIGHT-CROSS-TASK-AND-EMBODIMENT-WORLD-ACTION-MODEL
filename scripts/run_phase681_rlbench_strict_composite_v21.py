#!/usr/bin/env python3
"""MT15 replay with accepted, task-isolated observation-progress recovery."""

from __future__ import annotations

import json

import run_phase665_rlbench_strict_composite_v13_anchorfix as base


ROOT = base.runner.ROOT
SLIDE = "slide_cabinet_open"
OPEN = "open_fridge"
CLOSE = "close_fridge"
PLUG = "plug_charger_in_power_supply"
PUT = "put_umbrella_in_umbrella_stand"
CHECKPOINTS = {
    CLOSE: ROOT / "results/phase669_rlbench_close_fridge_observation_progress/selected/route_best.pt",
    PLUG: ROOT / "results/phase670_rlbench_plug_observation_progress/selected/route_best.pt",
    PUT: ROOT / "results/phase671_rlbench_put_observation_progress/selected/route_best.pt",
}
CLOSE_DECISION = ROOT / "results/phase666_rlbench_close_fridge_progress_recovery_selection/decision.json"
WEAK_DECISIONS = {
    PLUG: ROOT / "results/phase681_rlbench_weak_progress_selection/plug_decision.json",
    PUT: ROOT / "results/phase681_rlbench_weak_progress_selection/put_decision.json",
}
decisions = {task: json.loads(path.read_text()) for task, path in WEAK_DECISIONS.items()}
close_accepted = json.loads(CLOSE_DECISION.read_text()).get("accepted", False)
weak_accepted = [task for task, decision in decisions.items() if decision.get("accepted", False)]
accepted = ([CLOSE] if close_accepted else []) + weak_accepted
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    for task in accepted:
        command += [
            "--trajectory-route-observation-progress-task-checkpoint",
            f"{task}={CHECKPOINTS[task]}",
        ]
    active = [SLIDE, OPEN, *accepted]
    recovery = [OPEN, *accepted]
    command += [
        "--trajectory-route-observation-progress-tasks", *active,
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks", *recovery,
    ]
    for task in weak_accepted:
        threshold = float(decisions[task]["selected_calibration_variant"]["threshold"])
        command += [
            "--trajectory-route-observation-progress-task-incomplete-threshold",
            f"{task}={threshold}",
        ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase681-strict-composite-v21.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "task_isolated_progress_recovery_v21": {
        "accepted_tasks": accepted,
        "weak_task_decisions": {task: str(path) for task, path in WEAK_DECISIONS.items()},
        "close_fridge_decision": str(CLOSE_DECISION),
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
