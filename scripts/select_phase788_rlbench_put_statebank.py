#!/usr/bin/env python3
"""Select only fingerprint-paired, zero-regression PutUmbrella gains."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


TASK = "put_umbrella_in_umbrella_stand"
SEEDS = tuple(range(730072, 730080))


def rows(root: Path, variant: str):
    result_root = root / variant / "closed_loop_gate"
    return {
        seed: json.loads(
            (
                result_root
                / f"{TASK}_seed{seed}"
                / f"{TASK}.json"
            ).read_text()
        )["rollouts"][0]
        for seed in SEEDS
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    baseline = rows(args.root, "baseline")
    candidate = rows(args.root, "sparse_body")
    baseline_success = [seed for seed, row in baseline.items() if row["success"]]
    candidate_success = [seed for seed, row in candidate.items() if row["success"]]
    new = sorted(set(candidate_success) - set(baseline_success))
    lost = sorted(set(baseline_success) - set(candidate_success))
    mismatch = [
        seed
        for seed in SEEDS
        if candidate[seed].get("initial_observation_fingerprint")
        != baseline[seed].get("initial_observation_fingerprint")
    ]
    baseline_errors = sum(row.get("error") is not None for row in baseline.values())
    candidate_errors = sum(row.get("error") is not None for row in candidate.values())
    accepted = (
        len(new) >= 2
        and not lost
        and not mismatch
        and candidate_errors <= baseline_errors
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase788-put-statebank-decision.v1",
        "baseline_successes": len(baseline_success),
        "baseline_success_seeds": baseline_success,
        "candidate_successes": len(candidate_success),
        "candidate_success_seeds": candidate_success,
        "new_success_seeds": new,
        "lost_baseline_success_seeds": lost,
        "fingerprint_mismatch_seeds": mismatch,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "minimum_required_new_successes": 2,
        "accepted": accepted,
        "maximum_train_route_episode_index": 63,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    temporary = args.root / "decision.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, args.root / "decision.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
