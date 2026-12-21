#!/usr/bin/env python3
"""Build and verify fixed PutUmbrella reset states for selection episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import phase787_rlbench_put_state_entry as state_entry


state_entry.TASK = "put_umbrella_in_umbrella_stand"
state_entry.VARIATION = 0
# The simulator replays the object poses and RGB essentially exactly, while
# isolated point-cloud pixels vary by up to 0.17 mm from depth rasterization.
# Keep the 1 um mean-error bound and use a 0.20 mm single-pixel bound.
state_entry.MAX_POINT_CLOUD_ABS_ERROR_M = 2e-4
SEEDS = tuple(range(730064, 730072))
state_entry.SEEDS = SEEDS


def summarize(root: Path) -> None:
    rows = [
        json.loads((root / "verification" / f"seed{seed}.json").read_text())
        for seed in SEEDS
    ]
    payload = {
        "schema": "eiwam.rlbench-put-selection-fixed-reset-state-bank.v1",
        "task": state_entry.TASK,
        "variation": state_entry.VARIATION,
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "selection_seed_range": [730064, 730071],
        "entries": len(rows),
        "verified_entries": sum(bool(row["verified"]) for row in rows),
        "verified": len(rows) == len(SEEDS) and all(row["verified"] for row in rows),
        "fresh_process_per_build": True,
        "fresh_process_per_verification": True,
        "evaluator_only": True,
        "policy_privileged_state_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    if not payload["verified"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("build", "verify", "summarize"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.mode != "summarize" and args.seed not in SEEDS:
        raise ValueError("seed must be one of the fixed selection seeds")
    if args.mode == "build":
        state_entry.build(args.root, args.seed)
    elif args.mode == "verify":
        state_entry.verify(args.root, args.seed)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
