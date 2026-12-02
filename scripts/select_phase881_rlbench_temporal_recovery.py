#!/usr/bin/env python3
"""Strict selection decision for the three-step OpenFridge recovery head.

The candidate may advance only when all eight fixed selection episodes exist,
the baseline success is retained, at least one additional episode succeeds,
neither arm reports an error, and every paired initial-observation fingerprint
matches.  Validation (80--89) and sealed test episodes are never inspected.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


TASK = "open_fridge"
SEEDS = tuple(range(730064, 730072))


def rows(root: Path) -> dict[int, dict]:
    result_root = root / "closed_loop_gate"
    output: dict[int, dict] = {}
    for seed in SEEDS:
        path = result_root / f"{TASK}_seed{seed}" / f"{TASK}.json"
        payload = json.loads(path.read_text())
        if not payload.get("evaluation_complete"):
            raise RuntimeError(f"incomplete evaluation: {path}")
        rollout = payload.get("rollouts", [])
        if len(rollout) != 1 or int(rollout[0]["seed"]) != seed:
            raise RuntimeError(f"unexpected rollout contract: {path}")
        output[seed] = rollout[0]
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    baseline = rows(args.baseline)
    candidate = rows(args.candidate)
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
        len(candidate_success) > len(baseline_success)
        and not lost
        and not mismatch
        and baseline_errors == 0
        and candidate_errors == 0
    )
    payload = {
        "schema": "sparseroute-wam.rlbench-phase881-temporal-recovery-decision.v1",
        "task": TASK,
        "baseline_successes": len(baseline_success),
        "baseline_success_seeds": baseline_success,
        "candidate_successes": len(candidate_success),
        "candidate_success_seeds": candidate_success,
        "new_success_seeds": new,
        "lost_baseline_success_seeds": lost,
        "fingerprint_mismatch_seeds": mismatch,
        "baseline_errors": baseline_errors,
        "candidate_errors": candidate_errors,
        "accepted": accepted,
        "trials": len(SEEDS),
        "selection_episode_indices": [64, 71],
        "maximum_train_route_episode_index": 63,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, args.out)
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
