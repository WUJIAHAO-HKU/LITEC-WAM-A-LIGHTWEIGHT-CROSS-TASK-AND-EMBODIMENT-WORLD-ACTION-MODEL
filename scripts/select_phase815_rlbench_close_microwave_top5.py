#!/usr/bin/env python3
"""Strict same-source acceptance gate for the phase815 MT15 regression."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = (
    "reach_target",
    "close_box",
    "close_microwave",
    "plug_charger_in_power_supply",
    "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "close_fridge",
    "pick_and_lift",
    "open_box",
    "open_microwave",
    "unplug_charger",
    "toilet_seat_up",
    "open_fridge",
)
SEEDS = tuple(range(730072, 730080))


def load_rollouts(root: Path):
    rows = {}
    for path in root.glob("closed_loop_gate/**/*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for rollout in payload.get("rollouts", []):
            key = (str(rollout["task"]), int(rollout["seed"]))
            if key in rows:
                raise RuntimeError(f"duplicate rollout {key} in {root}")
            rows[key] = rollout
    return rows


def fingerprint(rollout):
    return rollout.get("actual_initial_observation_fingerprint") or rollout.get(
        "initial_observation_fingerprint"
    )


def requested_fingerprint(rollout):
    return rollout.get("initial_observation_fingerprint")


def actual_fingerprint(rollout):
    return rollout.get("actual_initial_observation_fingerprint")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("results/phase714_rlbench_strict_composite_v22"),
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        default=Path(
            "results/phase815_rlbench_strict_composite_v23_closemicrowave_top5"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "results/phase816_rlbench_close_microwave_top5_full_decision/decision.json"
        ),
    )
    args = parser.parse_args()

    expected = {(task, seed) for task in TASKS for seed in SEEDS}
    baseline = load_rollouts(args.baseline)
    candidate = load_rollouts(args.candidate)
    missing_baseline = sorted(expected - set(baseline))
    missing_candidate = sorted(expected - set(candidate))
    unexpected_baseline = sorted(set(baseline) - expected)
    unexpected_candidate = sorted(set(candidate) - expected)
    if missing_baseline or unexpected_baseline:
        raise RuntimeError(
            f"baseline contract violation: missing={missing_baseline} "
            f"unexpected={unexpected_baseline}"
        )
    if missing_candidate or unexpected_candidate:
        raise RuntimeError(
            f"candidate incomplete/invalid: missing={missing_candidate} "
            f"unexpected={unexpected_candidate}"
        )

    summary = json.loads((args.candidate / "summary.json").read_text(encoding="utf-8"))
    protocol = summary["protocol"]
    if protocol["optimization_episode_indices"] != [0, 63]:
        raise RuntimeError("candidate optimization split is not train0-63")
    if protocol["closed_loop_gate_episode_indices"] != [72, 79]:
        raise RuntimeError("candidate gate split is not dev72-79")
    if protocol["official_validation_used"] or protocol["sealed_test_used"]:
        raise RuntimeError("candidate used official validation or sealed test data")

    fingerprint_mismatches = []
    fingerprint_unavailable = []
    candidate_self_fingerprint_mismatches = []
    per_task = {}
    total_baseline = 0
    total_candidate = 0
    for task in TASKS:
        baseline_successes = {
            seed for seed in SEEDS if bool(baseline[(task, seed)].get("success"))
        }
        candidate_successes = {
            seed for seed in SEEDS if bool(candidate[(task, seed)].get("success"))
        }
        total_baseline += len(baseline_successes)
        total_candidate += len(candidate_successes)
        per_task[task] = {
            "baseline_successes": len(baseline_successes),
            "candidate_successes": len(candidate_successes),
            "new_success_seeds": sorted(candidate_successes - baseline_successes),
            "lost_success_seeds": sorted(baseline_successes - candidate_successes),
            "baseline_errors": sum(
                bool(baseline[(task, seed)].get("error")) for seed in SEEDS
            ),
            "candidate_errors": sum(
                bool(candidate[(task, seed)].get("error")) for seed in SEEDS
            ),
        }
        for seed in SEEDS:
            baseline_fingerprint = fingerprint(baseline[(task, seed)])
            candidate_fingerprint = fingerprint(candidate[(task, seed)])
            if baseline_fingerprint is None or candidate_fingerprint is None:
                fingerprint_unavailable.append([task, seed])
            elif baseline_fingerprint != candidate_fingerprint:
                fingerprint_mismatches.append([task, seed])
            requested = requested_fingerprint(candidate[(task, seed)])
            actual = actual_fingerprint(candidate[(task, seed)])
            if requested is not None and actual is not None and requested != actual:
                candidate_self_fingerprint_mismatches.append([task, seed])

    non_regressing = all(
        row["candidate_successes"] >= row["baseline_successes"]
        for row in per_task.values()
    )
    close_microwave_complete = per_task["close_microwave"]["candidate_successes"] == 8
    accepted = bool(
        not fingerprint_mismatches
        and not candidate_self_fingerprint_mismatches
        and non_regressing
        and close_microwave_complete
        and total_candidate >= 92
    )
    decision = {
        "schema": "sparseroute-wam.rlbench-phase816-full-same-source-decision.v1",
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "protocol": {
            "optimization_episode_indices": [0, 63],
            "closed_loop_gate_episode_indices": [72, 79],
            "official_validation_used": False,
            "sealed_test_used": False,
            "shared_body_frozen": True,
        },
        "expected_rollouts": 120,
        "baseline_successes": total_baseline,
        "candidate_successes": total_candidate,
        "baseline_rate": total_baseline / 120,
        "candidate_rate": total_candidate / 120,
        "fingerprint_mismatches": fingerprint_mismatches,
        "fingerprint_unavailable": fingerprint_unavailable,
        "candidate_self_fingerprint_mismatches": (
            candidate_self_fingerprint_mismatches
        ),
        "per_task": per_task,
        "acceptance": {
            "no_fingerprint_mismatches": not fingerprint_mismatches,
            "candidate_requested_actual_fingerprints_match": (
                not candidate_self_fingerprint_mismatches
            ),
            "no_task_count_regressions": non_regressing,
            "close_microwave_8_of_8": close_microwave_complete,
            "candidate_at_least_92_of_120": total_candidate >= 92,
            "accepted": accepted,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False))
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
