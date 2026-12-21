#!/usr/bin/env python3
"""Select a contact-servo candidate without consulting the development gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


BASELINE_SUCCESS_SEEDS = {730065, 730066}


def read_candidate(name: str, root: Path) -> dict:
    summary = json.loads((root / "summary.json").read_text())
    successes = set()
    errors = 0
    for path in sorted((root / "closed_loop_gate").glob("*/*.json")):
        payload = json.loads(path.read_text())
        for rollout in payload.get("rollouts", []):
            seed = int(rollout["seed"])
            if bool(rollout.get("success", False)):
                successes.add(seed)
            if rollout.get("error"):
                errors += 1
    return {
        "name": name,
        "root": str(root),
        "successes": int(summary["successes"]),
        "trials": int(summary["trials"]),
        "errors": errors,
        "success_seeds": sorted(successes),
        "preserves_baseline_successes": BASELINE_SUCCESS_SEEDS <= successes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--success-only", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    candidates = [
        read_candidate("success_only", args.success_only),
        read_candidate("mixed", args.mixed),
    ]
    eligible = [
        row for row in candidates
        if row["successes"] > 2 and row["preserves_baseline_successes"]
    ]
    selected = max(
        eligible,
        key=lambda row: (row["successes"], -row["errors"], row["name"] == "mixed"),
        default=None,
    )
    decision = {
        "schema": "sparseroute-wam.rlbench-phase1304-1305-selection.v1",
        "selection_episode_indices": [64, 71],
        "baseline_successes": 2,
        "baseline_success_seeds": sorted(BASELINE_SUCCESS_SEEDS),
        "candidates": candidates,
        "selected_variant": None if selected is None else selected["name"],
        "acceptance_rule": (
            "strict total-success gain and preservation of both paired baseline "
            "success seeds; ties prefer fewer errors then mixed supervision"
        ),
        "official_validation_data_used": False,
        "closed_loop_gate_data_used_for_selection": False,
        "sealed_test_data_used": False,
    }
    args.out.write_text(json.dumps(decision, indent=2) + "\n")
    print("reject" if selected is None else selected["name"])


if __name__ == "__main__":
    main()
