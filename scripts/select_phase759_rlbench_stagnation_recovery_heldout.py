#!/usr/bin/env python3
"""Require heldout improvement before Phase757 recovery heads enter MT15."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CAL = ROOT / "results/phase757_rlbench_stagnation_point_recovery_calibration/decision.json"
OUT = ROOT / "results/phase758_rlbench_stagnation_point_recovery_heldout"
DEST = ROOT / "results/phase759_rlbench_stagnation_recovery_selection"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
SEEDS = tuple(range(730076, 730080))


def outcomes(root: Path, task: str) -> tuple[list[int], int]:
    success, errors = [], 0
    for seed in SEEDS:
        row = json.loads((root / f"{task}_seed{seed}" / f"{task}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main() -> None:
    calibration = json.loads(CAL.read_text())["decisions"]
    decisions = {}
    for short, record in calibration.items():
        task = record["task"]
        if not record["accepted"]:
            decisions[short] = {"task": task, "accepted": False, "reason": "calibration_rejected", "selected": None}
            continue
        baseline_success, baseline_errors = outcomes(BASE, task)
        candidate_success, candidate_errors = outcomes(OUT / short / "closed_loop_gate", task)
        new = sorted(set(candidate_success) - set(baseline_success))
        accepted = len(candidate_success) >= len(baseline_success) + 1 and bool(new) and candidate_errors <= baseline_errors
        decisions[short] = {
            "task": task, "baseline_success_seeds": baseline_success,
            "candidate_success_seeds": candidate_success, "new_success_seeds": new,
            "baseline_errors": baseline_errors, "candidate_errors": candidate_errors,
            "accepted": accepted, "selected": record["selected"] if accepted else None,
        }
    payload = {
        "schema": "sparseroute-wam.rlbench-phase759-heldout-decision.v1",
        "calibration_episode_indices": [72, 75],
        "heldout_development_episode_indices": [76, 79],
        "official_validation_used": False, "sealed_test_used": False,
        "decisions": decisions,
    }
    DEST.mkdir(parents=True, exist_ok=True)
    temporary = DEST / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, DEST / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__": main()
