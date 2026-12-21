#!/usr/bin/env python3
"""Gate Phase751 candidates without accessing episodes 76+ or validation/test."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase751_rlbench_high_precision_point_residual_calibration"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASKS = {
    "plug": "plug_charger_in_power_supply",
    "put": "put_umbrella_in_umbrella_stand",
}
SEEDS = tuple(range(730072, 730076))


def outcomes(root: Path, task: str) -> tuple[list[int], int]:
    successful, errors = [], 0
    for seed in SEEDS:
        path = root / f"{task}_seed{seed}" / f"{task}.json"
        row = json.loads(path.read_text())["rollouts"][0]
        if bool(row["success"]):
            successful.append(seed)
        if row.get("error") is not None:
            errors += 1
    return successful, errors


def main() -> None:
    decisions = {}
    for short, task in TASKS.items():
        baseline_success, baseline_errors = outcomes(BASE, task)
        candidates = []
        for horizon in (2, 4):
            variant = f"{short}_h{horizon}_w025"
            run_root = OUT / variant / "closed_loop_gate"
            success, errors = outcomes(run_root, task)
            new_success = sorted(set(success) - set(baseline_success))
            minimum_total = len(baseline_success) + 1
            accepted = (
                len(success) >= minimum_total
                and len(new_success) >= 1
                and errors <= baseline_errors
            )
            candidates.append({
                "variant": variant,
                "horizon": horizon,
                "residual_weight": 0.25,
                "checkpoint": str(
                    ROOT
                    / f"results/phase749_rlbench_high_precision_point_route/selected_{short}_h{horizon}/route_best.pt"
                ),
                "successes": len(success),
                "success_seeds": success,
                "new_success_seeds": new_success,
                "errors": errors,
                "accepted": accepted,
            })
        passing = [row for row in candidates if row["accepted"]]
        selected = min(
            passing,
            key=lambda row: (-row["successes"], -len(row["new_success_seeds"]), row["errors"], row["horizon"]),
        ) if passing else None
        decisions[short] = {
            "task": task,
            "baseline_successes": len(baseline_success),
            "baseline_success_seeds": baseline_success,
            "baseline_errors": baseline_errors,
            "required": "at least one additional successful fixed seed with no error-count regression",
            "candidates": candidates,
            "accepted": selected is not None,
            "selected": selected,
        }
    payload = {
        "schema": "sparseroute-wam.rlbench-phase751-calibration-decision.v1",
        "calibration_episode_indices": [72, 75],
        "heldout_development_used": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "decisions": decisions,
    }
    temporary = OUT / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
