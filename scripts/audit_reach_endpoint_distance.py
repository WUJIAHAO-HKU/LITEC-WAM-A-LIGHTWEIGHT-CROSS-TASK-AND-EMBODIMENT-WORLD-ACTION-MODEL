#!/usr/bin/env python3
"""Read-only endpoint audit for paired RLBench reach-target rollouts."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = []
    for result in sorted(args.root.glob("closed_loop_gate/reach_target_seed*/reach_target.json")):
        seed = int(result.parent.name.split("reach_target_seed", 1)[1])
        rollout = json.loads(result.read_text())["rollouts"][0]
        logs = list((args.root / "policy_logs").glob(f"*reach_target_seed{seed}.log"))
        matches = [
            re.search(r"observation-grounded reach target (\[[^\n]+\])", log.read_text())
            for log in sorted(logs, key=lambda path: path.stat().st_mtime, reverse=True)
        ]
        match = next((value for value in matches if value is not None), None)
        if not match:
            raise ValueError(f"missing visible target in policy log for {seed}")
        target = np.asarray(ast.literal_eval(match.group(1)), dtype=np.float32)
        final = np.asarray(rollout["last_ee_pose"][:3], dtype=np.float32)
        rows.append({
            "seed": seed, "success": bool(rollout["success"]),
            "steps": int(rollout["steps"]),
            "final_target_distance_m": float(np.linalg.norm(final - target)),
            "observed_path_length_m": rollout["action_diagnostics"]["observed_path_length_m"],
            "recovery_count": rollout["recovery_count"],
        })
    print(json.dumps({
        "root": str(args.root), "completed": len(rows), "rows": rows,
        "mean_final_target_distance_m": float(np.mean([
            row["final_target_distance_m"] for row in rows
        ])) if rows else None,
    }, indent=2))


if __name__ == "__main__":
    main()
