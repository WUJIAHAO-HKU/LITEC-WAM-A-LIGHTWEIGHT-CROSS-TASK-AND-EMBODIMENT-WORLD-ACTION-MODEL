#!/usr/bin/env python3
"""Audit completed RLBench evaluator JSONs without treating partial gates as final."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--expected-per-task", type=int, default=8)
    args = parser.parse_args()
    reports = []
    for root in args.run_roots:
        task_rows: dict[str, list[dict]] = defaultdict(list)
        duplicate_keys = set()
        seen = set()
        for path in sorted((root / "closed_loop_gate").glob("*/*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            if not data.get("evaluation_complete") or data.get("completed_rollouts") != 1:
                continue
            rollout = data["rollouts"][0]
            task = str(rollout["task"])
            seed = int(rollout["seed"])
            key = (task, seed)
            if key in seen:
                duplicate_keys.add(key)
            seen.add(key)
            task_rows[task].append({"seed": seed, "success": bool(rollout["success"])})
        tasks = []
        for task, rows in sorted(task_rows.items()):
            completed = len(rows)
            successes = sum(row["success"] for row in rows)
            tasks.append({
                "task": task,
                "completed": completed,
                "expected": args.expected_per_task,
                "successes": successes,
                "rate_if_complete": successes / completed if completed == args.expected_per_task else None,
                "seeds": [row["seed"] for row in rows],
            })
        reports.append({
            "run": str(root),
            "completed": sum(row["completed"] for row in tasks),
            "successes_so_far": sum(row["successes"] for row in tasks),
            "tasks_complete": sum(row["completed"] == args.expected_per_task for row in tasks),
            "duplicate_task_seed_keys": sorted(duplicate_keys),
            "tasks": tasks,
        })
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
