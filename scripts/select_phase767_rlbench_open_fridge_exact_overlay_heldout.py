#!/usr/bin/env python3
"""Require an eight-seed net gain before full MT15 integration."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "open_fridge"


def outcomes(root: Path, seeds):
    success, errors = [], 0
    for seed in seeds:
        row = json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main():
    calibration = json.loads((ROOT / "results/phase765_rlbench_open_fridge_exact_reproduction/decision.json").read_text())
    held_root = ROOT / "results/phase766_rlbench_open_fridge_exact_overlay_heldout/closed_loop_gate"
    held_success, held_errors = outcomes(held_root, range(730076, 730080))
    baseline_all, baseline_errors = outcomes(
        ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate",
        range(730072, 730080),
    )
    cal_success = calibration["variants"]["overlay"]["success_seeds"]
    combined = sorted(set(cal_success) | set(held_success))
    accepted = (
        calibration["accepted"]
        and len(held_success) >= 3
        and held_errors <= 0
        and len(combined) > len(baseline_all)
        and len(set(combined) - set(baseline_all)) > 0
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase767-open-fridge-exact-overlay-decision.v1",
        "accepted": accepted,
        "calibration_success_seeds": cal_success,
        "heldout_success_seeds": held_success,
        "heldout_errors": held_errors,
        "combined_success_seeds": combined,
        "baseline_success_seeds": baseline_all,
        "baseline_errors": baseline_errors,
        "new_success_seeds": sorted(set(combined) - set(baseline_all)),
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    out = ROOT / "results/phase767_rlbench_open_fridge_exact_overlay_selection"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, out / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
