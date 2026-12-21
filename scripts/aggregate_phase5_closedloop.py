#!/usr/bin/env python3
"""Aggregate preregistered state-0 closed-loop results across six seeds."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path


SEEDS = list(range(20260829, 20260835))
KINDS = ("sparse", "dense")
SUITES = ("libero_spatial", "libero_object")
T_CRITICAL_95_DF5 = 2.570581835636305


def exact_sign_flip_p(values: list[float]) -> float:
    observed = abs(statistics.fmean(values))
    null = [
        abs(statistics.fmean(sign * value for sign, value in zip(signs, values)))
        for signs in itertools.product((-1, 1), repeat=len(values))
    ]
    return sum(value >= observed - 1e-15 for value in null) / len(null)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def seed29_suite_path(root: Path, kind: str, suite: str) -> Path:
    short = suite.removeprefix("libero_")
    return root / f"phase4_formal_dualview_{kind}_{short}_n3_pilot" / "result.json"


def later_path(root: Path, seed: int, kind: str) -> Path:
    return root / f"phase5_dualview_{kind}_seed{seed}_closedloop_n1" / "result.json"


def state0_rows(payload: dict, suite: str) -> list[dict]:
    suite_payload = payload[suite]
    rows = []
    for task in suite_payload["tasks"]:
        selected = [
            rollout for rollout in task["rollouts"]
            if rollout["initial_state_index"] == 0
        ]
        if len(selected) != 1:
            raise RuntimeError(
                f"expected one state-0 rollout for {suite} task {task['task_id']}, got {len(selected)}"
            )
        rollout = selected[0]
        rows.append({
            "suite": suite,
            "task_id": task["task_id"],
            "task_name": task["task_name"],
            "initial_state_index": 0,
            "success": bool(rollout["success"]),
            "steps": rollout["steps"],
            "termination": rollout["termination"],
        })
    if len(rows) != 10:
        raise RuntimeError(f"expected 10 tasks for {suite}, got {len(rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    runs: dict[str, list[dict]] = {kind: [] for kind in KINDS}
    for seed in SEEDS:
        for kind in KINDS:
            rows = []
            sources = []
            if seed == 20260829:
                for suite in SUITES:
                    path = seed29_suite_path(args.results_root, kind, suite)
                    payload = load_json(path)
                    rows.extend(state0_rows(payload, suite))
                    sources.append(str(path))
            else:
                path = later_path(args.results_root, seed, kind)
                payload = load_json(path)
                for suite in SUITES:
                    rows.extend(state0_rows(payload, suite))
                sources.append(str(path))
            suite_successes = {
                suite: sum(row["success"] for row in rows if row["suite"] == suite)
                for suite in SUITES
            }
            total = sum(row["success"] for row in rows)
            runs[kind].append({
                "seed": seed,
                "sources": sources,
                "successes": total,
                "trials": len(rows),
                "success_rate": total / len(rows),
                "suite_successes": suite_successes,
                "rollouts": rows,
            })

    summary = {}
    for kind, values in runs.items():
        rates = [row["success_rate"] for row in values]
        mean = statistics.fmean(rates)
        sample_std = statistics.stdev(rates)
        half_width = T_CRITICAL_95_DF5 * sample_std / math.sqrt(len(rates))
        summary[kind] = {
            "mean_success_rate": mean,
            "sample_std_success_rate": sample_std,
            "student_t_95_ci": [mean - half_width, mean + half_width],
            "pooled_successes": sum(row["successes"] for row in values),
            "pooled_trials": sum(row["trials"] for row in values),
            "per_seed_successes": [row["successes"] for row in values],
            "suite_mean_success_rate": {
                suite: statistics.fmean(
                    row["suite_successes"][suite] / 10 for row in values
                )
                for suite in SUITES
            },
        }

    paired_differences = [
        sparse["success_rate"] - dense["success_rate"]
        for sparse, dense in zip(runs["sparse"], runs["dense"])
    ]
    payload = {
        "schema": "sparseroute-wam.phase5-six-seed-state0-closedloop.v1",
        "seeds": SEEDS,
        "protocol": {
            "suites": list(SUITES),
            "tasks_per_suite": 10,
            "initial_state_indices": [0],
            "trials_per_task": 1,
            "max_steps": 300,
            "use_wrist": True,
        },
        "runs": runs,
        "summary": summary,
        "paired": {
            "sparse_minus_dense_mean": statistics.fmean(paired_differences),
            "sparse_minus_dense_sample_std": statistics.stdev(paired_differences),
            "two_sided_exact_sign_flip_p": exact_sign_flip_p(paired_differences),
            "per_seed": paired_differences,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "sparse": summary["sparse"],
        "dense": summary["dense"],
        "paired": payload["paired"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
