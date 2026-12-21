#!/usr/bin/env python3
"""Strict task-isolated PutUmbrella observation-closed-loop gate.

All trajectory and geometric statistics are restricted to optimization episodes
0--63.  Calibration (72--75) and held-out development (76--79) are selected by
the launcher through ``PHASE577_SPLIT``; episodes 80+ are never loaded.
"""

from __future__ import annotations

import json
import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TASK = "put_umbrella_in_umbrella_stand"
TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
SPLIT = os.environ.get("PHASE577_SPLIT", "calibration").strip().lower()
SPLITS = {
    "calibration": tuple(range(730072, 730076)),
    "heldout": tuple(range(730076, 730080)),
}
if SPLIT not in SPLITS:
    raise ValueError("PHASE577_SPLIT must be calibration or heldout")

parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-root", str(TRAJECTORY_ROOT),
        "--trajectory-route-tasks", TASK,
        "--trajectory-route-max-train-episode-index", "63",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", "4",
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", "0.04",
        "--trajectory-route-max-rotation", "0.20",
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment",
        "--trajectory-route-umbrella-grasp-alignment-tasks", TASK,
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance", "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
    ]


runner.TASKS = (TASK,)
runner.SEEDS = SPLITS[SPLIT]
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase577-put-observation-closed-loop-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "observation_modalities": ["front_rgbd", "wrist_rgbd", "ee_pose", "gripper"],
    "manual_grasp_transform_compensation": False,
    "simulator_privileged_state_used": False,
    "task_isolated": True,
    "development_split": SPLIT,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
}

parent_summarize = runner.summarize


def summarize(adapter, out):
    summary = parent_summarize(adapter, out)
    summary["protocol"]["closed_loop_gate_episode_indices"] = (
        [72, 75] if SPLIT == "calibration" else [76, 79]
    )
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, out / "summary.json")
    return summary


runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
