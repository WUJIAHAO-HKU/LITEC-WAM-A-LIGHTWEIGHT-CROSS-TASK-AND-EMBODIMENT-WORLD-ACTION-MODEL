#!/usr/bin/env python3
"""Aggregate six-seed parameter-matched SparseRoute-WAM ablations."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path


SEEDS = list(range(20260829, 20260835))
VARIANTS = ("dense", "original_sparse", "total_matched", "active_matched")
METRICS = (
    "action_flow_loss", "continuous_action_mae_raw", "event_bce", "frame_l1",
    "gripper_sign_accuracy", "sampled_action_mae_normalized",
    "sampled_action_mse_normalized",
)
T_CRITICAL_95_DF5 = 2.570581835636305


def directory(root: Path, seed: int, variant: str) -> Path:
    if variant in ("dense", "original_sparse"):
        kind = "dense" if variant == "dense" else "sparse"
        phase = "phase4" if seed == 20260829 else "phase5"
        return root / f"{phase}_formal_dualview_{kind}_100k_windows_seed{seed}"
    hidden = 776 if variant == "total_matched" else 952
    return root / f"phase6_formal_dualview_sparse_{variant}_h{hidden}_100k_windows_seed{seed}"


def estimate(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    half = T_CRITICAL_95_DF5 * std / math.sqrt(len(values))
    return {"mean": mean, "sample_std": std, "student_t_95_ci": [mean - half, mean + half], "values": values}


def exact_p(values: list[float]) -> float:
    observed = abs(statistics.fmean(values))
    null = [
        abs(statistics.fmean(sign * value for sign, value in zip(signs, values)))
        for signs in itertools.product((-1, 1), repeat=len(values))
    ]
    return sum(value >= observed - 1e-15 for value in null) / len(null)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = {variant: [] for variant in VARIANTS}
    for variant in VARIANTS:
        for seed in SEEDS:
            root = directory(args.results_root, seed, variant)
            train = json.loads((root / "result.json").read_text())
            test = json.loads((root / "openloop_test512.json").read_text())
            if not train.get("passed") or not test.get("passed"):
                raise RuntimeError(f"incomplete run: {root}")
            runs[variant].append({
                "seed": seed,
                "directory": str(root),
                "wall_seconds": train["wall_seconds"],
                "peak_gib": max(row["peak_gib"] for row in train["memory"]),
                "parameter_counts": test["parameter_counts"],
                "metrics": test["metrics"],
            })
    summary = {
        variant: {
            metric: estimate([row["metrics"][metric] for row in rows])
            for metric in METRICS
        }
        for variant, rows in runs.items()
    }
    comparisons = {}
    for variant in ("original_sparse", "total_matched", "active_matched"):
        for reference in ("dense", "original_sparse"):
            if variant == reference:
                continue
            key = f"{variant}_minus_{reference}"
            comparisons[key] = {}
            for metric in METRICS:
                differences = [
                    left["metrics"][metric] - right["metrics"][metric]
                    for left, right in zip(runs[variant], runs[reference])
                ]
                comparisons[key][metric] = {
                    "mean": statistics.fmean(differences),
                    "sample_std": statistics.stdev(differences),
                    "two_sided_exact_sign_flip_p": exact_p(differences),
                    "per_seed": differences,
                }
    payload = {
        "schema": "sparseroute-wam.phase6-matched-six-seed-openloop.v1",
        "seeds": SEEDS,
        "protocol": {"windows": 512, "split": "test", "flow_steps": 8},
        "runs": runs,
        "summary": summary,
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "raw_mae": {variant: summary[variant]["continuous_action_mae_raw"]["mean"] for variant in VARIANTS},
        "frame_l1": {variant: summary[variant]["frame_l1"]["mean"] for variant in VARIANTS},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
