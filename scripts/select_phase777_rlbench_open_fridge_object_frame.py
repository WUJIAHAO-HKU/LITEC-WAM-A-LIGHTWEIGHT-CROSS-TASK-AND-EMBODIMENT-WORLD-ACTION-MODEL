#!/usr/bin/env python3
"""Gate the object-frame head on all eight nested-development seeds."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CAL = ROOT / "results/phase775_rlbench_open_fridge_object_frame_calibration"
HELD = ROOT / "results/phase776_rlbench_open_fridge_object_frame_heldout"
OUT = ROOT / "results/phase777_rlbench_open_fridge_object_frame_decision"
BASE = ROOT / "results/phase714_rlbench_strict_composite_v22/closed_loop_gate"
TASK = "open_fridge"
SEEDS = tuple(range(730072, 730080))


def rollout(root: Path, seed: int) -> dict:
    return json.loads((root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text())["rollouts"][0]


def outcomes(root_for_seed):
    success, errors = [], 0
    for seed in SEEDS:
        row = rollout(root_for_seed(seed), seed)
        if bool(row["success"]):
            success.append(seed)
        if row.get("error") is not None:
            errors += 1
    return success, errors


def main():
    phase775 = json.loads((CAL / "decision.json").read_text())
    selected = phase775.get("selected")
    if not selected:
        raise RuntimeError("Phase775 did not select a candidate")
    variant = selected["variant"]
    baseline, baseline_errors = outcomes(lambda _seed: BASE)
    candidate, candidate_errors = outcomes(
        lambda seed: CAL / variant / "closed_loop_gate" if seed <= 730075 else HELD / "closed_loop_gate"
    )
    new = sorted(set(candidate) - set(baseline))
    lost = sorted(set(baseline) - set(candidate))
    accepted = len(new) >= 2 and not lost and candidate_errors <= baseline_errors
    payload = {
        "schema": "sparseroute-wam.rlbench-phase777-open-fridge-object-frame-decision.v1",
        "variant": variant,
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
        "development_episode_indices": [72, 79],
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "decision.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, OUT / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
