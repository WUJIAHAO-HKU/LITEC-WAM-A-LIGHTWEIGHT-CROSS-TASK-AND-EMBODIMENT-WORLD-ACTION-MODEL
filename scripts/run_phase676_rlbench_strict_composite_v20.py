#!/usr/bin/env python3
"""One MT15 replay for all strictly accepted progress-route heads."""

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
DECISIONS = {
    CLOSE: ROOT / "results/phase666_rlbench_close_fridge_progress_recovery_selection/decision.json",
    PLUG: ROOT / "results/phase672_rlbench_plug_progress_recovery_selection/decision.json",
    PUT: ROOT / "results/phase674_rlbench_put_progress_recovery_selection/decision.json",
}
ACCEPTED = [task for task, path in DECISIONS.items()
            if json.loads(path.read_text()).get("accepted", False)]
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    for task in ACCEPTED:
        command += ["--trajectory-route-observation-progress-task-checkpoint",
                    f"{task}={CHECKPOINTS[task]}"]
    # The inherited global v4 estimator is the accepted Slide head. Keep it
    # active while task-specific estimators extend the model independently.
    active = [SLIDE, OPEN, *ACCEPTED]
    command += [
        "--trajectory-route-observation-progress-tasks", *active,
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks", *active,
    ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase676-strict-composite-v20.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "accepted_task_isolated_progress_routes": {
        "tasks": ACCEPTED,
        "selection_decisions": {task: str(DECISIONS[task]) for task in ACCEPTED},
        "checkpoints": {task: str(CHECKPOINTS[task]) for task in ACCEPTED},
        "maximum_train_only_route_candidates": 3,
        "minimum_policy_step": 74, "cursor_stall_window": 28,
        "incomplete_progress_threshold": 0.98,
        "shared_body_frozen": True, "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
