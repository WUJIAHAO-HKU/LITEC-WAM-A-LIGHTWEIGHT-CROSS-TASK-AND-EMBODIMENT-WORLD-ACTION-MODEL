#!/usr/bin/env python3
"""Promote only a broad two-seed net improvement on eight development seeds."""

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
    calibration = json.loads((ROOT / "results/phase769_rlbench_open_fridge_event_release_calibration/decision.json").read_text())
    selected = calibration["selected"]
    held_success, held_errors = outcomes(
        ROOT / "results/phase770_rlbench_open_fridge_event_release_heldout/closed_loop_gate",
        range(730076, 730080),
    )
    baseline, baseline_errors = outcomes(
        ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate",
        range(730072, 730080),
    )
    combined = sorted(set(selected["success_seeds"]) | set(held_success))
    new = sorted(set(combined) - set(baseline))
    lost = sorted(set(baseline) - set(combined))
    accepted = (
        held_errors <= baseline_errors
        and not lost
        and len(new) >= 2
        and len(combined) >= len(baseline) + 2
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase771-open-fridge-event-release-decision.v1",
        "accepted": accepted,
        "event_release_after": selected["event_release_after"],
        "calibration_success_seeds": selected["success_seeds"],
        "heldout_success_seeds": held_success,
        "heldout_errors": held_errors,
        "combined_success_seeds": combined,
        "baseline_success_seeds": baseline,
        "baseline_errors": baseline_errors,
        "new_success_seeds": new,
        "lost_baseline_success_seeds": lost,
        "required_net_new_successes": 2,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    out = ROOT / "results/phase771_rlbench_open_fridge_event_release_selection"
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, out / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
