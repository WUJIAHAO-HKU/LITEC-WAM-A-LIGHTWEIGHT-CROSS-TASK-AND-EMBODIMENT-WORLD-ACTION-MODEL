#!/usr/bin/env python3
"""Strict PutUmbrella release-stage RGB-D calibration variants.

The variants leave the successful grasp/carry route untouched and differ only
in observation-driven pre-release endpoint estimation.  All learned geometry
comes from episodes 0--63; variants are compared on calibration episodes
72--75, then exactly one may advance to the held-out 76--79 gate.
"""

from __future__ import annotations

import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


TRAJECTORY_ROOT = runner.ROOT / "data/rlbench_mt15_rgbd_pilot"
TASK = "put_umbrella_in_umbrella_stand"
VARIANT = os.environ.get("PHASE547_VARIANT", "visual_release")
SPLIT = os.environ.get("PHASE547_SPLIT", "calibration")
VARIANTS = {
    "visual_release": (),
    "visual_direct_tip": ("--trajectory-route-put-direct-tip-alignment",),
    "visual_carry_tip": ("--trajectory-route-put-carry-tip-memory",),
    "visual_direct_carry": (
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-carry-tip-memory",
    ),
}
if VARIANT not in VARIANTS:
    raise ValueError(f"unsupported Phase547 variant: {VARIANT}")
if SPLIT not in {"calibration", "heldout"}:
    raise ValueError(f"unsupported Phase547 split: {SPLIT}")
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += [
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
        "--trajectory-route-put-release-visual-alignment",
        *VARIANTS[VARIANT],
    ]
    return command


runner.TASKS = (TASK,)
runner.SEEDS = (
    tuple(range(730072, 730076))
    if SPLIT == "calibration"
    else tuple(range(730076, 730080))
)
runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    f"sparseroute-wam.rlbench-phase547-put-{VARIANT}-{SPLIT}.v1"
)
runner.POLICY_METADATA_EXTRA = {
    "shared_adapter_frozen": True,
    "trajectory_route_enabled": True,
    "trajectory_route_episode_indices": [0, 63],
    "trajectory_route_tasks": [TASK],
    "put_grasp_route_changed": False,
    "put_release_visual_alignment": True,
    "put_direct_tip_alignment": (
        "--trajectory-route-put-direct-tip-alignment" in VARIANTS[VARIANT]
    ),
    "put_carry_tip_memory": (
        "--trajectory-route-put-carry-tip-memory" in VARIANTS[VARIANT]
    ),
    "variant": VARIANT,
    "calibration_episode_indices": [72, 75],
    "heldout_development_episode_indices": [76, 79],
    "heldout_development_used": SPLIT == "heldout",
    "official_validation_data_used": False,
    "sealed_test_data_used": False,
    "simulator_privileged_state_used": False,
}


if __name__ == "__main__":
    runner.main()
