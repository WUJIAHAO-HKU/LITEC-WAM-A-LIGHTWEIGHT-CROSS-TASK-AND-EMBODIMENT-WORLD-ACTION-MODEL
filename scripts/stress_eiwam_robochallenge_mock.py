#!/usr/bin/env python3
"""Bounded official-mock HTTP/action-queue stress test for EI-WAM."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIENT_ROOT = ROOT / "external" / "RoboChallengeInference"
sys.path.insert(0, str(CLIENT_ROOT))

from robot.interface_client import InterfaceClient  # noqa: E402
from run_eiwam_robochallenge import EIWAMARX5Policy  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--poll-seconds", type=float, default=0.01)
    parser.add_argument("--max-joint-step", type=float, default=0.08)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    policy = EIWAMARX5Policy(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=args.adapter_checkpoint,
        manifest=args.manifest,
        task=args.task,
        anchor_weight=1.0,
        execution_horizon=1,
        max_joint_step=args.max_joint_step,
    )
    client = InterfaceClient("eiwam_mock_user", mock=True)
    client.update_job_info("eiwam_mock_job", "eiwam_mock_arx5")
    client.start_motion()
    inference_latencies = []
    observation_timestamps = []
    pending_polls = 0
    posted = 0
    started = time.perf_counter()
    while posted < args.steps:
        state = client.get_state(
            [224, 224], ["high", "left_hand", "right_hand"], "leftjoint"
        )
        if not state or state.get("state") != "normal":
            time.sleep(args.poll_seconds)
            continue
        if int(state.get("pending_actions", 0)) != 0:
            pending_polls += 1
            time.sleep(args.poll_seconds)
            continue
        inference_started = time.perf_counter()
        actions = policy.run_policy(state)
        inference_latencies.append(time.perf_counter() - inference_started)
        array = np.asarray(actions, dtype=np.float32)
        current = np.asarray(state["action"], dtype=np.float32)
        if array.shape != (1, 7) or not np.all(np.isfinite(array)):
            raise RuntimeError(f"invalid action output: {array.shape}")
        if np.max(np.abs(array[0, :6] - current[:6])) > args.max_joint_step + 1e-6:
            raise RuntimeError("joint clamp violation")
        client.post_actions(actions, policy.duration, "leftjoint")
        observation_timestamps.append(float(state["timestamp"]))
        posted += 1
    elapsed = time.perf_counter() - started
    values = np.asarray(inference_latencies)
    gaps = np.diff(np.asarray(observation_timestamps))
    payload = {
        "schema": "sparseroute-wam.ei-arx5-official-mock-stress.v1",
        "steps": posted,
        "elapsed_seconds": elapsed,
        "actions_per_second": posted / elapsed,
        "pending_polls": pending_polls,
        "inference_median_seconds": float(np.median(values)),
        "inference_p95_seconds": float(np.quantile(values, 0.95)),
        "observation_gap_median_seconds": float(np.median(gaps)) if len(gaps) else 0.0,
        "observation_gap_p95_seconds": float(np.quantile(gaps, 0.95)) if len(gaps) else 0.0,
        "action_type": "leftjoint",
        "action_shape": [1, 7],
        "camera_api_order": ["high", "left_hand", "right_hand"],
        "camera_model_map": {
            "cam_global": "right_hand",
            "cam_arm": "left_hand",
            "cam_side": "high",
        },
        "duration_seconds": policy.duration,
        "max_joint_step_radians": args.max_joint_step,
        "all_finite": True,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
