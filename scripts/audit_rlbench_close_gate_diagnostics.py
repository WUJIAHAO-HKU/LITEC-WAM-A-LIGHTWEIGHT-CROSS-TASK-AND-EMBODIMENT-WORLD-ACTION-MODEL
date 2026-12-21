#!/usr/bin/env python3
"""Read-only counterfactual of generic PointRoute close-distance thresholds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--task", required=True)
    parser.add_argument("--action-scale", type=float, default=0.12)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    task_index = checkpoint["tasks"].index(args.task)
    mean = np.asarray(checkpoint["target_mean"][task_index], np.float32)
    std = np.asarray(checkpoint["target_std"][task_index], np.float32)
    limit = np.asarray(checkpoint["target_abs_q995"][task_index], np.float32)
    rows = []
    for path in sorted(args.diagnostics.glob("*_step*.npz")):
        with np.load(path) as data:
            output = np.asarray(data["model_output"], np.float32)
            step = int(data["step"])
        action = (output[:6] * std + mean) * args.action_scale
        action = np.clip(action, -limit, limit)
        distance = float(np.linalg.norm(action[:3]) / args.action_scale)
        rows.append({"step": step, "open_logit": float(output[6]),
                     "predicted_goal_distance_m": distance})
    close_ready = [row for row in rows if row["open_logit"] < 0]
    thresholds = (0.008, 0.012, 0.02, 0.03, 0.04, 0.05)
    print(json.dumps({
        "task": args.task, "frames": len(rows),
        "first_gripper_close_vote": close_ready[0] if close_ready else None,
        "min_distance_during_close_vote_m": (
            min(row["predicted_goal_distance_m"] for row in close_ready)
            if close_ready else None
        ),
        "first_close_vote_passing_threshold": {
            str(threshold): next((row for row in close_ready
                                  if row["predicted_goal_distance_m"] <= threshold), None)
            for threshold in thresholds
        },
    }, indent=2))


if __name__ == "__main__":
    main()
