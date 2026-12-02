#!/usr/bin/env python3
"""Weak-task development gate for observation-anchored trajectory routing.

The checkpoint is fitted on episodes 0--63 and selected on 64--71.  This
closed-loop gate uses only episodes 72--79; official validation and sealed test
episodes remain inaccessible to the tuning loop.
"""

from __future__ import annotations

import os
from pathlib import Path

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
WEAK_TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_microwave",
    "open_fridge",
)
PROGRESS_CHECKPOINT = Path(
    os.environ.get("EIWAM_PHASE513_PROGRESS_CHECKPOINT", "")
).expanduser()
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    if not PROGRESS_CHECKPOINT.is_file():
        raise FileNotFoundError(
            "set EIWAM_PHASE513_PROGRESS_CHECKPOINT to a selected "
            "nested-train-only PointRoute-v4 checkpoint"
        )
    command = parent_policy_command(adapter, port)
    command += [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", *WEAK_TASKS,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-observation-progress-checkpoint",
        str(PROGRESS_CHECKPOINT.resolve()),
        "--trajectory-route-observation-progress-anchor",
        "--trajectory-route-observation-progress-max-advance", "0.05",
        "--trajectory-route-observation-progress-slack-frames", "8",
    ]
    return command


runner.TASKS = WEAK_TASKS
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase513-trainonly-observation-progress-gate.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_configuration": "single_shared_stable_global_v1",
    "trajectory_route_tasks": list(WEAK_TASKS),
    "observation_progress_enabled": True,
    "observation_progress_checkpoint": str(PROGRESS_CHECKPOINT),
    "observation_progress_train_episode_indices": [0, 63],
    "observation_progress_selection_episode_indices": [64, 71],
    "observation_progress_max_advance": 0.05,
    "observation_progress_slack_frames": 8,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
}


if __name__ == "__main__":
    runner.main()
