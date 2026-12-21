#!/usr/bin/env python3
"""Select only fingerprint-paired, zero-regression OpenFridge gains."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase783_rlbench_open_fridge_statebank"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730080))


def rows(variant: str):
    root = OUT / variant / "closed_loop_gate"
    return {
        seed: json.loads(
            (root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text()
        )["rollouts"][0]
        for seed in SEEDS
    }


def main():
    baseline = rows("baseline")
    baseline_success = [s for s, row in baseline.items() if bool(row["success"])]
    baseline_errors = sum(row.get("error") is not None for row in baseline.values())
    candidates = []
    for variant in ("raw", "gated"):
        candidate = rows(variant)
        success = [s for s, row in candidate.items() if bool(row["success"])]
        errors = sum(row.get("error") is not None for row in candidate.values())
        fingerprint_mismatch = [
            seed for seed in SEEDS
            if candidate[seed].get("initial_observation_fingerprint")
            != baseline[seed].get("initial_observation_fingerprint")
        ]
        new = sorted(set(success) - set(baseline_success))
        lost = sorted(set(baseline_success) - set(success))
        candidates.append({
            "variant": variant, "successes": len(success), "success_seeds": success,
            "new_success_seeds": new, "lost_baseline_success_seeds": lost,
            "errors": errors, "fingerprint_mismatch_seeds": fingerprint_mismatch,
            "accepted": len(new) >= 2 and not lost and not fingerprint_mismatch
            and errors <= baseline_errors,
        })
    passing = [row for row in candidates if row["accepted"]]
    selected = min(passing, key=lambda row: (-row["successes"], row["errors"], row["variant"])) if passing else None
    payload = {
        "schema": "sparseroute-wam.rlbench-phase783-open-fridge-statebank-decision.v1",
        "baseline_successes": len(baseline_success),
        "baseline_success_seeds": baseline_success,
        "baseline_errors": baseline_errors,
        "candidates": candidates, "accepted": selected is not None, "selected": selected,
        "minimum_required_new_successes": 2,
        "development_episode_indices": [72, 79],
        "official_validation_used": False, "sealed_test_used": False,
    }
    tmp = OUT / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
