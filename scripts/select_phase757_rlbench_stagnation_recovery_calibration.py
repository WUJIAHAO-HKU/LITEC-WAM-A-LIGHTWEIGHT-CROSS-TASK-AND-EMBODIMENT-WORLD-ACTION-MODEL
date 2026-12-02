#!/usr/bin/env python3
"""Select a stagnation-triggered recovery only if fixed-seed coverage expands."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase757_rlbench_stagnation_point_recovery_calibration"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASKS = {"plug": "plug_charger_in_power_supply", "put": "put_umbrella_in_umbrella_stand"}
SEEDS = tuple(range(730072, 730076))


def outcomes(root: Path, task: str) -> tuple[list[int], int]:
    success, errors = [], 0
    for seed in SEEDS:
        row = json.loads((root / f"{task}_seed{seed}" / f"{task}.json").read_text())["rollouts"][0]
        if bool(row["success"]): success.append(seed)
        if row.get("error") is not None: errors += 1
    return success, errors


def main() -> None:
    decisions = {}
    for short, task in TASKS.items():
        baseline_success, baseline_errors = outcomes(BASE, task)
        candidates = []
        for path in sorted(OUT.glob(f"{short}_h*_w*/summary.json")):
            name = path.parent.name
            horizon = int(name.split("_h", 1)[1].split("_", 1)[0])
            weight = int(name.rsplit("_w", 1)[1]) / 100.0
            success, errors = outcomes(path.parent / "closed_loop_gate", task)
            new = sorted(set(success) - set(baseline_success))
            accepted = len(success) >= len(baseline_success) + 1 and bool(new) and errors <= baseline_errors
            candidates.append({
                "variant": name, "horizon": horizon, "residual_weight": weight,
                "checkpoint": str(ROOT / f"results/phase749_rlbench_high_precision_point_route/selected_{short}_h{horizon}/route_best.pt"),
                "successes": len(success), "success_seeds": success,
                "new_success_seeds": new, "errors": errors, "accepted": accepted,
            })
        passing = [row for row in candidates if row["accepted"]]
        selected = min(passing, key=lambda r: (-r["successes"], r["errors"], r["residual_weight"], r["horizon"])) if passing else None
        decisions[short] = {
            "task": task, "baseline_success_seeds": baseline_success,
            "baseline_errors": baseline_errors, "candidates": candidates,
            "accepted": selected is not None, "selected": selected,
        }
    payload = {
        "schema": "sparseroute-wam.rlbench-phase757-stagnation-recovery-decision.v1",
        "calibration_episode_indices": [72, 75], "heldout_development_used": False,
        "official_validation_used": False, "sealed_test_used": False,
        "trigger": {"window": 12, "threshold_m": 0.003, "minimum_step": 20, "cooldown": 8, "maximum_triggers": 8},
        "decisions": decisions,
    }
    temporary = OUT / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__": main()
