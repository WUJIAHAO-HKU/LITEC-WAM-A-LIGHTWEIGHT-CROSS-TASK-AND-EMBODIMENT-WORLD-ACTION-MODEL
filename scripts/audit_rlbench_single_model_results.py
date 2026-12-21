#!/usr/bin/env python3
"""Rank comparable RLBench rollout summaries without replay-based composites."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--min-trials", type=int, default=40)
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    rows = []
    for root in args.roots:
        for path in root.glob("*/summary.json"):
            try:
                payload = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            policy = payload.get("policy", {})
            if not isinstance(policy, dict):
                continue
            trials = int(payload.get("trials", 0))
            successes = payload.get("successes")
            if trials < args.min_trials or not isinstance(successes, int):
                continue
            if not 0 <= successes <= trials:
                continue
            if not isinstance(payload.get("per_task"), dict):
                continue
            replay = bool(policy.get("trajectory_route_enabled", False))
            task_correction = bool(policy.get("task_specific_corrections_enabled", False))
            hand_servo = bool(policy.get("hand_authored_servo_enabled", False))
            auxiliary = [key for key in policy if key.endswith("_tasks")
                         and policy[key] and ("servo" in key or "rgbd" in key)]
            rows.append({
                "path": str(path), "successes": successes, "trials": trials,
                "rate": successes / trials,
                "task_count": len(payload["per_task"]),
                "adapter": policy.get("adapter"),
                "trajectory_replay": replay,
                "task_correction": task_correction,
                "hand_servo": hand_servo,
                "auxiliary_control_keys": auxiliary,
                "single_learned_policy_candidate": (
                    not replay and not task_correction and not hand_servo
                    and not auxiliary and bool(policy.get("adapter"))
                ),
            })
    rows.sort(key=lambda row: (row["single_learned_policy_candidate"],
                               row["task_count"], row["rate"], row["trials"]),
              reverse=True)
    print(json.dumps(rows[:args.limit], indent=2))


if __name__ == "__main__":
    main()
