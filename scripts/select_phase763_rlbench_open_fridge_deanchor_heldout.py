#!/usr/bin/env python3
"""Accept de-anchoring only on combined calibration+heldout improvement."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CAL = ROOT / "results/phase761_rlbench_open_fridge_deanchor_calibration/decision.json"
HOLD = ROOT / "results/phase762_rlbench_open_fridge_deanchor_heldout/closed_loop_gate"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
OUT = ROOT / "results/phase763_rlbench_open_fridge_deanchor_selection"
TASK = "open_fridge"


def outcomes(root: Path, seeds: range) -> tuple[list[int], int]:
    success, errors = [], 0
    for seed in seeds:
        row = json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main() -> None:
    calibration = json.loads(CAL.read_text())
    selected = calibration["selected"]
    base_cal, base_cal_errors = outcomes(BASE, range(730072, 730076))
    base_hold, base_hold_errors = outcomes(BASE, range(730076, 730080))
    candidate_hold, candidate_hold_errors = outcomes(HOLD, range(730076, 730080))
    candidate_cal = selected["success_seeds"]
    accepted = (
        len(candidate_hold) >= len(base_hold)
        and candidate_hold_errors <= base_hold_errors
        and len(candidate_cal) + len(candidate_hold) > len(base_cal) + len(base_hold)
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase763-open-fridge-deanchor-heldout-decision.v1",
        "baseline_calibration_success_seeds": base_cal,
        "candidate_calibration_success_seeds": candidate_cal,
        "baseline_heldout_success_seeds": base_hold,
        "candidate_heldout_success_seeds": candidate_hold,
        "baseline_errors": base_cal_errors + base_hold_errors,
        "candidate_errors": selected["errors"] + candidate_hold_errors,
        "accepted": accepted, "selected": selected if accepted else None,
        "official_validation_used": False, "sealed_test_used": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = OUT / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__": main()
