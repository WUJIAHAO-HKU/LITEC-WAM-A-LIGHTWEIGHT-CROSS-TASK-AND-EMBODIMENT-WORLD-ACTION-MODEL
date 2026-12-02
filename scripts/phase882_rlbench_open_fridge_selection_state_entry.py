#!/usr/bin/env python3
"""Build/verify fixed OpenFridge reset states for selection episodes 64--71."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import phase784_rlbench_open_fridge_state_entry as state_entry


SEEDS = tuple(range(730064, 730072))


def summarize(root: Path) -> None:
    rows = [
        json.loads((root / "verification" / f"seed{seed}.json").read_text())
        for seed in SEEDS
    ]
    payload = {
        "schema": "eiwam.rlbench-open-fridge-selection-fixed-reset-state-bank.v1",
        "task": state_entry.TASK,
        "variation": state_entry.VARIATION,
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "entries": len(rows),
        "verified_entries": sum(bool(row["verified"]) for row in rows),
        "verified": len(rows) == len(SEEDS) and all(row["verified"] for row in rows),
        "fresh_process_per_build": True,
        "fresh_process_per_verification": True,
        "policy_privileged_state_used": False,
        "selection_episode_indices": [64, 71],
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
        raise ValueError("seed must be one of the eight fixed selection seeds")
    if args.mode == "build":
        state_entry.build(args.root, args.seed)
    elif args.mode == "verify":
        state_entry.verify(args.root, args.seed)
    else:
        summarize(args.root)


if __name__ == "__main__":
    main()
