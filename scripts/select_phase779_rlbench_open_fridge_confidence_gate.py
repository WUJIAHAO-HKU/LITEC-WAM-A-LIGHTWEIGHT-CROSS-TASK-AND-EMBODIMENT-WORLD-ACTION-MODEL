#!/usr/bin/env python3
"""Accept confidence gating only for a two-success gain without regression."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase779_rlbench_open_fridge_confidence_gate"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730080))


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
    baseline, baseline_errors = outcomes(BASE)
    candidate, candidate_errors = outcomes(OUT / "closed_loop_gate")
    new = sorted(set(candidate) - set(baseline))
    lost = sorted(set(baseline) - set(candidate))
    accepted = len(new) >= 2 and not lost and candidate_errors <= baseline_errors
    payload = {
        "schema": "sparseroute-wam.rlbench-phase779-open-fridge-confidence-gate-decision.v1",
        "baseline_successes": len(baseline),
        "baseline_success_seeds": baseline,
        "candidate_successes": len(candidate),
        "candidate_success_seeds": candidate,
        "new_success_seeds": new,
        "lost_baseline_success_seeds": lost,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "accepted": accepted,
        "minimum_required_new_successes": 2,
        "maximum_apply_norm_m": 0.003,
        "development_episode_indices": [72, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    tmp = OUT / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
