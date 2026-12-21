#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


VARIANTS = ("full", "world_zero", "dense_all", "no_task_repair")
FILES = (
    "spatial0.json",
    "spatial3.json",
    "object1.json",
    "object9.json",
    "libero10_task5.json",
)


def outcomes(root: Path, variant: str) -> dict[str, bool]:
    rows: dict[str, bool] = {}
    for filename in FILES:
        payload = json.loads((root / variant / filename).read_text(encoding="utf-8"))
        for suite in ("libero_spatial", "libero_object", "libero_10"):
            for task in payload.get(suite, {}).get("tasks", []):
                for rollout in task["rollouts"]:
                    key = (
                        f"{suite}:task{task['task_id']}:"
                        f"state{rollout['initial_state_index']}"
                    )
                    if key in rows:
                        raise RuntimeError(f"duplicate rollout key: {key}")
                    rows[key] = bool(rollout["success"])
    if len(rows) != 50:
        raise RuntimeError(f"{variant} has {len(rows)} outcomes, expected 50")
    return rows


def wilson(successes: int, trials: int) -> list[float]:
    z = 1.959963984540054
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials**2)) / denominator
    return [center - margin, center + margin]


def exact_mcnemar(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(left_only, right_only) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    all_rows = {name: outcomes(args.root, name) for name in VARIANTS}
    reference_keys = set(all_rows["full"])
    if any(set(rows) != reference_keys for rows in all_rows.values()):
        raise RuntimeError("paired rollout keys do not match")

    full = all_rows["full"]
    summary = {}
    for name, rows in all_rows.items():
        successes = sum(rows.values())
        full_only = sum(full[key] and not rows[key] for key in reference_keys)
        variant_only = sum(rows[key] and not full[key] for key in reference_keys)
        summary[name] = {
            "successes": successes,
            "trials": 50,
            "rate": successes / 50.0,
            "wilson_95": wilson(successes, 50),
            "delta_vs_full_percentage_points": 2.0 * (successes - sum(full.values())),
            "discordant": {
                "full_only": full_only,
                "variant_only": variant_only,
            },
            "paired_exact_mcnemar_p": exact_mcnemar(full_only, variant_only),
        }

    result = {
        "schema": "ei-wam.phase1401-final-checkpoint-paired-ablation.v1",
        "protocol": {
            "checkpoint": "Phase52 frozen final checkpoint",
            "tasks": [
                "LIBERO-Spatial task0",
                "LIBERO-Spatial task3",
                "LIBERO-Object task1",
                "LIBERO-Object task9",
                "LIBERO-10 task5",
            ],
            "initial_state_indices": list(range(10)),
            "paired_rollouts_per_condition": 50,
            "single_component_changes": {
                "world_zero": "identical weights; zero only the causal world-innovation vector",
                "dense_all": "identical weights; change sparse Top-2 dynamics to all 8 experts",
                "no_task_repair": "restore only Phase52 language rows 7 and 54 (256 scalars)",
            },
        },
        "results": summary,
        "boundary": (
            "no_task_repair is a task-local language-interface ablation, not the "
            "cross-embodiment low-rank adapter ablation; the latter is evaluated "
            "separately on ARX5 because LIBERO has no active embodiment wrapper."
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
