#!/usr/bin/env python3
"""Select only a reproducible OpenFridge overlay with new seed coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase765_rlbench_open_fridge_exact_reproduction"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730076))


def outcomes(root: Path):
    success, errors = [], 0
    for seed in SEEDS:
        row = json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]
        if bool(row["success"]):
            success.append(seed)
        if row.get("error") is not None:
            errors += 1
    return success, errors


def main():
    baseline_success, baseline_errors = outcomes(BASE)
    rows = {}
    for variant in ("legacy", "overlay"):
        success, errors = outcomes(OUT / variant / "closed_loop_gate")
        rows[variant] = {
            "successes": len(success),
            "success_seeds": success,
            "new_success_seeds": sorted(set(success) - set(baseline_success)),
            "errors": errors,
        }
    overlay = rows["overlay"]
    accepted = (
        overlay["successes"] > len(baseline_success)
        and bool(overlay["new_success_seeds"])
        and overlay["errors"] <= baseline_errors
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase765-open-fridge-exact-reproduction-decision.v1",
        "baseline_success_seeds": baseline_success,
        "baseline_errors": baseline_errors,
        "variants": rows,
        "historical_phase642_reproduced": rows["legacy"]["successes"] >= 2,
        "accepted": accepted,
        "selected": "overlay" if accepted else None,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    tmp = OUT / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
