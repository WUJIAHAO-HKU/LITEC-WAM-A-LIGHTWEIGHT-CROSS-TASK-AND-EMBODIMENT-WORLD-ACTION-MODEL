#!/usr/bin/env python3
"""Read-only status of individual completed RLBench rollout JSONs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    for root in args.roots:
        tasks = defaultdict(lambda: {"successes": 0, "trials": 0, "errors": 0,
                                     "gripper_closed": [], "gripper_transitions": []})
        for path in sorted((root / "closed_loop_gate").glob("*/*.json")):
            try:
                rows = json.loads(path.read_text())["rollouts"]
            except (OSError, ValueError, KeyError):
                continue
            if len(rows) != 1 or "success" not in rows[0]:
                continue
            row = rows[0]
            task = path.stem
            tasks[task]["trials"] += 1
            tasks[task]["successes"] += int(bool(row["success"]))
            tasks[task]["errors"] += int(row.get("error") is not None)
            diag = row.get("action_diagnostics") or {}
            if "gripper_closed_fraction" in diag:
                tasks[task]["gripper_closed"].append(diag["gripper_closed_fraction"])
            if "gripper_transitions" in diag:
                tasks[task]["gripper_transitions"].append(diag["gripper_transitions"])
        print(json.dumps({"root": str(root), "total_completed": sum(
            info["trials"] for info in tasks.values()), "per_task": tasks}, indent=2))


if __name__ == "__main__":
    main()
