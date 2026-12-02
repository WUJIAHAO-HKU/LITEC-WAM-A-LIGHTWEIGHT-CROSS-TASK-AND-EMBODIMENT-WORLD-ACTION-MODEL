#!/usr/bin/env python3
"""Read-only audit of converted 7D expert-action/EE-position timing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--episodes", type=int, default=45)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    root = Path(payload["converted_root"])
    pairs = []
    for item in payload["episodes"]:
        if item["split"] != "train":
            continue
        episode = root / item["relative_path"]
        action = np.load(episode / "actions.npy")[:, :3]
        xyz = np.load(episode / "ee_pose.npy")[:, :3]
        if len(action) < 3:
            continue
        pairs.append((action[:-2], xyz[1:-1] - xyz[:-2],
                      action[1:-1], xyz[2:] - xyz[1:-1]))
        if len(pairs) >= args.episodes:
            break
    action_t = np.concatenate([row[0] for row in pairs])
    next_delta = np.concatenate([row[1] for row in pairs])
    action_t1 = np.concatenate([row[2] for row in pairs])
    next_delta1 = np.concatenate([row[3] for row in pairs])
    metrics = {
        "episodes": len(pairs), "transitions": len(action_t),
        "action_t_vs_delta_t_to_t1_mae_m": float(np.mean(np.abs(action_t - next_delta))),
        "action_t1_vs_delta_t_to_t1_mae_m": float(np.mean(np.abs(action_t1 - next_delta))),
        "action_t1_vs_delta_t1_to_t2_mae_m": float(np.mean(np.abs(action_t1 - next_delta1))),
        "action_t_vs_delta_t_to_t1_corr": float(np.corrcoef(action_t.ravel(), next_delta.ravel())[0, 1]),
        "action_t1_vs_delta_t_to_t1_corr": float(np.corrcoef(action_t1.ravel(), next_delta.ravel())[0, 1]),
        "action_t1_vs_delta_t1_to_t2_corr": float(np.corrcoef(action_t1.ravel(), next_delta1.ravel())[0, 1]),
        "action_mean_abs_m": float(np.mean(np.abs(action_t))),
        "observed_delta_mean_abs_m": float(np.mean(np.abs(next_delta))),
    }
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
