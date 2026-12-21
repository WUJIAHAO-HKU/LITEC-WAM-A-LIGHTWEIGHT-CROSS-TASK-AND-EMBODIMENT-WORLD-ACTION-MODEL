#!/usr/bin/env python3
"""Pair contemporary Phase52 and wrapper LIBERO reruns under one protocol."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from compare_phase101_libero_retention import TASKS, load_task


def exact_mcnemar_two_sided(regressions: int, gains: int) -> float:
    discordant = regressions + gains
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(regressions, gains) + 1))
    return min(1.0, 2.0 * tail / (2**discordant))


def load_flat(root: Path) -> dict:
    return {
        name: load_task(root / f"{name}.json", suite, task_id, trials)
        for name, (suite, task_id, trials) in TASKS.items()
    }


def representative_success(tasks: dict) -> int:
    return sum(
        tasks[name]["successes"]
        if name != "spatial0"
        else sum(tasks[name]["by_state"][state]["success"] for state in range(10))
        for name in TASKS
    )


def compare(reference: dict, candidate: dict) -> dict:
    task_rows = {}
    for name, (_, _, trials) in TASKS.items():
        regressions = []
        gains = []
        for state in range(trials):
            left = reference[name]["by_state"][state]
            right = candidate[name]["by_state"][state]
            if left["environment_seed"] != right["environment_seed"]:
                raise RuntimeError(f"environment seed mismatch for {name} state {state}")
            if left["success"] and not right["success"]:
                regressions.append(state)
            elif not left["success"] and right["success"]:
                gains.append(state)
        task_rows[name] = {
            "baseline_successes": reference[name]["successes"],
            "candidate_successes": candidate[name]["successes"],
            "trials": trials,
            "success_delta": candidate[name]["successes"] - reference[name]["successes"],
            "regression_states": regressions,
            "gain_states": gains,
            "mcnemar_exact_two_sided_p": exact_mcnemar_two_sided(
                len(regressions), len(gains)
            ),
        }
    baseline_representative = representative_success(reference)
    candidate_representative = representative_success(candidate)
    return {
        "task_results": task_rows,
        "spatial0_pressure": {
            "baseline": reference["spatial0"]["successes"],
            "candidate": candidate["spatial0"]["successes"],
            "trials": 50,
        },
        "five_task_representative": {
            "baseline": baseline_representative,
            "candidate": candidate_representative,
            "trials": 50,
        },
        "empirical_non_degradation": (
            candidate["spatial0"]["successes"]
            >= reference["spatial0"]["successes"]
            and candidate_representative >= baseline_representative
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--arx5-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = load_flat(args.baseline_root)
    rlbench = load_flat(args.rlbench_root)
    arx5 = load_flat(args.arx5_root)
    payload = {
        "schema": "sparseroute-wam.phase101-contemporary-paired-retention.v1",
        "protocol": "same fixed states, seeds, observations and original Phase52 service contract",
        "baseline_root": str(args.baseline_root.resolve()),
        "rlbench_wrapper": compare(baseline, rlbench),
        "arx5_wrapper": compare(baseline, arx5),
        "interpretation_boundary": (
            "Contemporary paired reruns control for replay variance. Historical 43/50 "
            "and 48/50 remain the original Phase52 reference, not a deterministic oracle."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2) + "\n"
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
