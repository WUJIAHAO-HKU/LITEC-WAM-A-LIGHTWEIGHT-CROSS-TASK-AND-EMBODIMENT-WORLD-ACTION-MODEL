#!/usr/bin/env python3
"""Aggregate the preregistered six-seed dual-view open-loop experiment."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path


SEEDS = list(range(20260829, 20260835))
METRICS = [
    "action_flow_loss", "continuous_action_mae_raw", "event_bce", "frame_l1",
    "gripper_sign_accuracy", "sampled_action_mae_normalized",
    "sampled_action_mse_normalized",
]
T_CRITICAL_95_DF5 = 2.570581835636305


def estimate(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    sample_std = statistics.stdev(values)
    half_width = T_CRITICAL_95_DF5 * sample_std / math.sqrt(len(values))
    return {
        "mean": mean,
        "sample_std": sample_std,
        "student_t_95_ci": [mean - half_width, mean + half_width],
        "values": values,
    }


def exact_sign_flip_p(values: list[float]) -> float:
    observed = abs(statistics.fmean(values))
    null = [
        abs(statistics.fmean(sign * value for sign, value in zip(signs, values)))
        for signs in itertools.product((-1, 1), repeat=len(values))
    ]
    return sum(value >= observed - 1e-15 for value in null) / len(null)


def result_dir(root: Path, seed: int, kind: str) -> Path:
    prefix = "phase4" if seed == 20260829 else "phase5"
    return root / f"{prefix}_formal_dualview_{kind}_100k_windows_seed{seed}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows: dict[str, list[dict]] = {"sparse": [], "dense": []}
    for seed in SEEDS:
        for kind in rows:
            directory = result_dir(args.results_root, seed, kind)
            train = json.loads((directory / "result.json").read_text())
            evaluation = json.loads((directory / "openloop_test512.json").read_text())
            if not train.get("passed") or not evaluation.get("passed"):
                raise RuntimeError(f"incomplete run: {directory}")
            rows[kind].append(
                {
                    "seed": seed,
                    "training_wall_seconds": train["wall_seconds"],
                    "peak_gib": max(item["peak_gib"] for item in train["memory"]),
                    "parameter_counts": evaluation["parameter_counts"],
                    "metrics": evaluation["metrics"],
                }
            )
    summary = {}
    for kind, values in rows.items():
        summary[kind] = {
            metric: estimate([row["metrics"][metric] for row in values])
            for metric in METRICS
        }
    paired = {}
    for metric in METRICS:
        differences = [
            sparse["metrics"][metric] - dense["metrics"][metric]
            for sparse, dense in zip(rows["sparse"], rows["dense"])
        ]
        paired[metric] = {
            "sparse_minus_dense_mean": statistics.fmean(differences),
            "sparse_minus_dense_sample_std": statistics.stdev(differences),
            "two_sided_exact_sign_flip_p": exact_sign_flip_p(differences),
            "per_seed": differences,
        }
    payload = {
        "schema": "sparseroute-wam.phase5-six-seed-openloop.v1",
        "seeds": SEEDS,
        "protocol": {"windows": 512, "split": "test", "flow_steps": 8},
        "runs": rows,
        "summary": summary,
        "paired": paired,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "raw_mae": {k: v["continuous_action_mae_raw"]["mean"] for k, v in summary.items()},
        "gripper": {k: v["gripper_sign_accuracy"]["mean"] for k, v in summary.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
