#!/usr/bin/env python3
"""Bounded official Table30-v2 local_stub stress test for the unified ARX5 client."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIENT_ROOT = ROOT / "external" / "RoboChallengeInference_table30_v2"
sys.path.insert(0, str(CLIENT_ROOT))

from robot.interface_client import InterfaceClient  # noqa: E402
from run_eiwam_robochallenge_table30_v2 import (  # noqa: E402
    PromptRoutedEIWAMARX5Policy,
)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=10, help="Steps per prompt.")
    parser.add_argument("--poll-seconds", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-joint-step", type=float, default=0.08)
    parser.add_argument("--execution-horizon", type=int, default=8)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"),
    )
    parser.add_argument(
        "--adapter-map",
        type=Path,
        default=Path("results/phase72_eiwam_full_arx5_selection/task_adapter_map.json"),
    )
    parser.add_argument(
        "--calibration-map",
        type=Path,
        default=Path("results/phase72_eiwam_full_arx5_selection/task_gripper_calibration_map.json"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/robochallenge_arx5_eiwam_v4_7tasks.json"),
    )
    parser.add_argument("--trajectory-recovery-root", type=Path, default=None)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError("steps must be positive")

    policy = PromptRoutedEIWAMARX5Policy(
        base_checkpoint=project_path(args.base_checkpoint),
        adapter_map=project_path(args.adapter_map),
        calibration_map=project_path(args.calibration_map),
        manifest=project_path(args.manifest),
        flow_steps=12,
        anchor_weight=None,
        execution_horizon=args.execution_horizon,
        max_joint_step=args.max_joint_step,
        trajectory_recovery_root=(
            None
            if args.trajectory_recovery_root is None
            else project_path(args.trajectory_recovery_root)
        ),
    )
    client = InterfaceClient("eiwam_table30_v2_local_stub", local_endpoint=True)
    client.update_job_info("eiwam_local_stub_job", "eiwam_local_stub_arx5")
    client.start_motion()
    all_latencies = []
    total_posted = 0
    total_pending_polls = 0
    per_prompt = []
    started = time.perf_counter()
    try:
        for prompt in args.prompt:
            prompt_latencies = []
            posted = 0
            pending_polls = 0
            while posted < args.steps:
                state = client.get_state(
                    [224, 224], ["cam_global", "cam_arm", "cam_side"], "leftjoint"
                )
                if not state or state.get("state") != "normal":
                    time.sleep(args.poll_seconds)
                    continue
                if int(state.get("pending_actions", 0)) != 0:
                    pending_polls += 1
                    time.sleep(args.poll_seconds)
                    continue
                before = time.perf_counter()
                actions = policy.run_policy(state, prompt=prompt)
                latency = time.perf_counter() - before
                prompt_latencies.append(latency)
                all_latencies.append(latency)
                array = np.asarray(actions, dtype=np.float32)
                current = np.asarray(state["action"], dtype=np.float32)
                if array.shape != (args.execution_horizon, 7) or not np.all(np.isfinite(array)):
                    raise RuntimeError(f"invalid unified-client action: {array.shape}")
                if np.max(np.abs(array[:, :6] - current[None, :6])) > args.max_joint_step + 1e-6:
                    raise RuntimeError("unified-client joint clamp violation")
                client.post_actions(actions, policy.duration, "leftjoint")
                posted += 1
            values = np.asarray(prompt_latencies, dtype=np.float64)
            per_prompt.append(
                {
                    "prompt": prompt,
                    "active_task": policy.active_task,
                    "steps": posted,
                    "pending_polls": pending_polls,
                    "inference_median_seconds": float(np.median(values)),
                    "inference_p95_seconds": float(np.quantile(values, 0.95)),
                }
            )
            total_posted += posted
            total_pending_polls += pending_polls
    finally:
        client.end_motion()
    elapsed = time.perf_counter() - started
    values = np.asarray(all_latencies, dtype=np.float64)
    payload = {
        "schema": "sparseroute-wam.table30-v2-official-demo-local_stub.v2",
        "official_entrypoint": str(CLIENT_ROOT / "demo.py"),
        "official_entrypoint_sha256": sha256(CLIENT_ROOT / "demo.py"),
        "prompts": args.prompt,
        "active_task": policy.active_task,
        "per_prompt": per_prompt,
        "steps": total_posted,
        "pending_polls": total_pending_polls,
        "elapsed_seconds": elapsed,
        "inference_median_seconds": float(np.median(values)),
        "inference_p95_seconds": float(np.quantile(values, 0.95)),
        "image_type": ["cam_global", "cam_arm", "cam_side"],
        "action_type": "leftjoint",
        "action_shape": [args.execution_horizon, 7],
        "execution_horizon": args.execution_horizon,
        "duration_seconds": policy.duration,
        "max_joint_step_radians": args.max_joint_step,
        "all_finite": True,
        "single_shared_active_model_parameters": sum(
            parameter.numel() for parameter in policy.policy.model.parameters()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
