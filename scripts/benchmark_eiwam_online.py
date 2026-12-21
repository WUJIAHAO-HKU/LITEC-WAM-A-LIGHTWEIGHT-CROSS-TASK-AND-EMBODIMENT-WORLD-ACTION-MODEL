#!/usr/bin/env python3
"""Benchmark the deployment-equivalent cached EI-WAM online path."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from run_eiwam_robochallenge import EIWAMARX5Policy


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gripper-calibration", type=Path, default=None)
    parser.add_argument("--task", required=True)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()

    policy = EIWAMARX5Policy(
        base_checkpoint=args.base_checkpoint,
        adapter_checkpoint=args.adapter_checkpoint,
        manifest=args.manifest,
        task=args.task,
        gripper_calibration=args.gripper_calibration,
        anchor_weight=1.0,
        execution_horizon=1,
    )
    rng = np.random.default_rng(20260901)
    image = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("failed to encode benchmark image")
    image_bytes = encoded.tobytes()
    action = np.asarray(policy.normalizer.action_mean, dtype=np.float32)
    latencies = []
    outputs = []
    start_timestamp = time.time()
    for index in range(args.iterations):
        state = {
            "timestamp": start_timestamp + index * policy.duration,
            "action": action.tolist(),
            "images": {
                "high": image_bytes,
                "left_hand": image_bytes,
                "right_hand": image_bytes,
            },
        }
        synchronize()
        started = time.perf_counter()
        output = np.asarray(policy.run_policy(state), dtype=np.float32)
        synchronize()
        latencies.append(time.perf_counter() - started)
        outputs.append(output)
    values = np.asarray(latencies[1:] if len(latencies) > 1 else latencies)
    output = outputs[-1]
    if output.shape != (1, 7) or not np.all(np.isfinite(output)):
        raise RuntimeError(f"invalid online output: shape={output.shape}")
    if np.max(np.abs(output[0, :6] - action[:6])) > policy.max_joint_step + 1e-6:
        raise RuntimeError("online output violated max joint step")
    payload = {
        "schema": "sparseroute-wam.ei-arx5-online-benchmark.v1",
        "iterations": args.iterations,
        "warmup_seconds": latencies[0],
        "median_seconds": float(np.median(values)),
        "p95_seconds": float(np.quantile(values, 0.95)),
        "minimum_seconds": float(values.min()),
        "maximum_seconds": float(values.max()),
        "output_shape": list(output.shape),
        "all_finite": True,
        "cached_visual_frames": len(policy.visual_features),
        "visual_encodes_per_replan": 3,
        "legacy_visual_encodes_per_replan": 3 * policy.context_frames,
        "execution_horizon": policy.execution_horizon,
        "duration_seconds": policy.duration,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
