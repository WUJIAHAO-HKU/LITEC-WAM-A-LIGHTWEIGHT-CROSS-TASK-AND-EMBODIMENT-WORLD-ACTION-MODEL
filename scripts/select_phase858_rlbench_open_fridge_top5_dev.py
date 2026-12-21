#!/usr/bin/env python3
"""No-regression development gate for selected OpenFridge top-5 recovery."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


TASK = "open_fridge"
SEEDS = tuple(range(730072, 730080))


def rows(root: Path) -> dict[int, dict]:
    result_root = root / "closed_loop_gate"
    return {
        seed: json.loads(
            (result_root / f"{TASK}_seed{seed}" / f"{TASK}.json").read_text()
        )["rollouts"][0]
        for seed in SEEDS
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--selection-decision", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--schema",
        default="sparseroute-wam.rlbench-phase858-open-fridge-top5-dev-decision.v1",
    )
    args = parser.parse_args()

    selection = json.loads(args.selection_decision.read_text())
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
        bool(selection.get("accepted"))
        and len(candidate_success) > len(baseline_success)
        and not lost
        and not mismatch
        and candidate_errors <= baseline_errors
    )
    payload = {
        "schema": args.schema,
        "selection_accepted": bool(selection.get("accepted")),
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
        "development_episode_indices": [72, 79],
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
