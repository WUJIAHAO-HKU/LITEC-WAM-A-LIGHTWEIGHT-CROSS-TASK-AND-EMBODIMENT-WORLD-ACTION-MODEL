#!/usr/bin/env python3
"""Strict same-source gate for the CloseMicrowave top-5 retry candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASK = "close_microwave"
SEEDS = tuple(range(730072, 730080))


def load_rollouts(root: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    for path in root.glob(f"closed_loop_gate/{TASK}_seed*/{TASK}.json"):
        payload = json.loads(path.read_text())
        for rollout in payload.get("rollouts", []):
            if rollout.get("task") == TASK:
                rows[int(rollout["seed"])] = rollout
    missing = sorted(set(SEEDS) - set(rows))
    if missing:
        raise RuntimeError(f"missing {TASK} seeds: {missing}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = load_rollouts(args.baseline_root)
    candidate = load_rollouts(args.candidate_root)
    baseline_success = {s for s, r in baseline.items() if r.get("success")}
    candidate_success = {s for s, r in candidate.items() if r.get("success")}
    mismatches = [
        seed
        for seed in SEEDS
        if baseline[seed].get("initial_observation_fingerprint")
        != candidate[seed].get("initial_observation_fingerprint")
    ]
    new_success = sorted(candidate_success - baseline_success)
    lost_success = sorted(baseline_success - candidate_success)
    baseline_errors = sum(baseline[s].get("error") is not None for s in SEEDS)
    candidate_errors = sum(candidate[s].get("error") is not None for s in SEEDS)
    accepted = (
        len(new_success) >= 2
        and not lost_success
        and not mismatches
        and candidate_errors <= baseline_errors
    )
    decision = {
        "schema": "sparseroute-wam.rlbench-phase814-close-microwave-top5-decision.v1",
        "task": TASK,
        "baseline_source": str(args.baseline_root),
        "candidate_source": str(args.candidate_root),
        "baseline_successes": len(baseline_success),
        "baseline_success_seeds": sorted(baseline_success),
        "candidate_successes": len(candidate_success),
        "candidate_success_seeds": sorted(candidate_success),
        "new_success_seeds": new_success,
        "lost_baseline_success_seeds": lost_success,
        "fingerprint_mismatch_seeds": mismatches,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "minimum_required_new_successes": 2,
        "accepted": accepted,
        "maximum_train_route_candidates": 5,
        "alternate_after_policy_steps": 12,
        "maximum_train_route_episode_index": 63,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
