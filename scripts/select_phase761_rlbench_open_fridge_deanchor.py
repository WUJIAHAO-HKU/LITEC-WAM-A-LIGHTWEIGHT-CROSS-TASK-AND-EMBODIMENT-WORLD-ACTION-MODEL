#!/usr/bin/env python3
"""Select OpenFridge de-anchoring on fixed calibration episodes only."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase761_rlbench_open_fridge_deanchor_calibration"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730076))


def outcomes(root: Path) -> tuple[list[int], int]:
    success, errors = [], 0
    for seed in SEEDS:
        row = json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main() -> None:
    baseline_success, baseline_errors = outcomes(BASE)
    rows = []
    for path in sorted(OUT.glob("*/summary.json")):
        success, errors = outcomes(path.parent / "closed_loop_gate")
        rows.append({
            "variant": path.parent.name, "successes": len(success),
            "success_seeds": success, "new_success_seeds": sorted(set(success) - set(baseline_success)),
            "errors": errors,
        })
    passing = [r for r in rows if r["successes"] > len(baseline_success) and r["errors"] <= baseline_errors]
    selected = min(passing, key=lambda r: (-r["successes"], r["errors"], 0 if r["variant"] == "exact" else 1)) if passing else None
    payload = {
        "schema": "sparseroute-wam.rlbench-phase761-open-fridge-deanchor-decision.v1",
        "baseline_success_seeds": baseline_success, "baseline_errors": baseline_errors,
        "candidates": rows, "accepted": selected is not None, "selected": selected,
        "calibration_episode_indices": [72, 75], "heldout_development_used": False,
        "official_validation_used": False, "sealed_test_used": False,
    }
    temporary = OUT / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__": main()
