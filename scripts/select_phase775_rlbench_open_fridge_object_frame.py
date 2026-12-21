#!/usr/bin/env python3
"""Select an OpenFridge object frame only on expanded fixed-seed coverage."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase775_rlbench_open_fridge_object_frame_calibration"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730076))


def outcomes(root: Path):
    success, errors = [], 0
    for seed in SEEDS:
        row = json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main():
    baseline, baseline_errors = outcomes(BASE)
    rows = []
    for variant in ("mean", "broad"):
        success, errors = outcomes(OUT / variant / "closed_loop_gate")
        new = sorted(set(success) - set(baseline))
        lost = sorted(set(baseline) - set(success))
        rows.append({
            "variant": variant, "successes": len(success),
            "success_seeds": success, "new_success_seeds": new,
            "lost_baseline_success_seeds": lost, "errors": errors,
            "accepted": len(success) >= 2 and bool(new) and not lost
            and errors <= baseline_errors,
        })
    passing = [row for row in rows if row["accepted"]]
    selected = min(
        passing,
        key=lambda row: (-row["successes"], row["errors"], row["variant"]),
    ) if passing else None
    payload = {
        "schema": "sparseroute-wam.rlbench-phase775-open-fridge-object-frame-decision.v1",
        "baseline_success_seeds": baseline, "baseline_errors": baseline_errors,
        "candidates": rows, "accepted": selected is not None,
        "selected": selected,
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "official_validation_used": False, "sealed_test_used": False,
    }
    tmp = OUT / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
