#!/usr/bin/env python3
"""Aggregate matched sparse and existing baselines on state-0 LIBERO control."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from aggregate_phase5_closedloop import (
    SEEDS, SUITES, T_CRITICAL_95_DF5, exact_sign_flip_p,
    later_path, seed29_suite_path, state0_rows,
)


VARIANTS = ("dense", "original_sparse", "total_matched", "active_matched")


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def rows_for(root: Path, seed: int, variant: str) -> tuple[list[dict], list[str]]:
    if variant in ("dense", "original_sparse"):
        kind = "dense" if variant == "dense" else "sparse"
        if seed == 20260829:
            rows, sources = [], []
            for suite in SUITES:
                path = seed29_suite_path(root, kind, suite)
                rows.extend(state0_rows(load_json(path), suite)); sources.append(str(path))
            return rows, sources
        path = later_path(root, seed, kind)
    else:
        hidden = 776 if variant == "total_matched" else 952
        path = root / f"phase6_dualview_sparse_{variant}_h{hidden}_seed{seed}_closedloop_n1" / "result.json"
    payload = load_json(path)
    rows = []
    for suite in SUITES:
        rows.extend(state0_rows(payload, suite))
    return rows, [str(path)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {variant: [] for variant in VARIANTS}
    for variant in VARIANTS:
        for seed in SEEDS:
            rows, sources = rows_for(args.results_root, seed, variant)
            successes = sum(row["success"] for row in rows)
            runs[variant].append({
                "seed": seed, "sources": sources, "successes": successes,
                "trials": len(rows), "success_rate": successes / len(rows),
                "suite_successes": {
                    suite: sum(row["success"] for row in rows if row["suite"] == suite)
                    for suite in SUITES
                },
                "rollouts": rows,
            })
    summary = {}
    for variant, values in runs.items():
        rates = [row["success_rate"] for row in values]
        mean, std = statistics.fmean(rates), statistics.stdev(rates)
        half = T_CRITICAL_95_DF5 * std / math.sqrt(len(rates))
        summary[variant] = {
            "mean_success_rate": mean, "sample_std_success_rate": std,
            "student_t_95_ci": [mean - half, mean + half],
            "pooled_successes": sum(row["successes"] for row in values),
            "pooled_trials": sum(row["trials"] for row in values),
            "per_seed_successes": [row["successes"] for row in values],
            "suite_mean_success_rate": {
                suite: statistics.fmean(row["suite_successes"][suite] / 10 for row in values)
                for suite in SUITES
            },
        }
    comparisons = {}
    for variant in ("original_sparse", "total_matched", "active_matched"):
        for reference in ("dense", "original_sparse"):
            if variant == reference:
                continue
            differences = [
                left["success_rate"] - right["success_rate"]
                for left, right in zip(runs[variant], runs[reference])
            ]
            comparisons[f"{variant}_minus_{reference}"] = {
                "mean": statistics.fmean(differences),
                "sample_std": statistics.stdev(differences),
                "two_sided_exact_sign_flip_p": exact_sign_flip_p(differences),
                "per_seed": differences,
            }
    payload = {
        "schema": "sparseroute-wam.phase6-matched-six-seed-state0-closedloop.v1",
        "seeds": SEEDS,
        "protocol": {"suites": list(SUITES), "tasks_per_suite": 10, "initial_state_indices": [0], "trials_per_task": 1, "max_steps": 300, "use_wrist": True},
        "runs": runs, "summary": summary, "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "summary": summary, "comparisons": comparisons}, sort_keys=True))


if __name__ == "__main__":
    main()
