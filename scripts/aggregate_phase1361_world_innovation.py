#!/usr/bin/env python3
"""Aggregate second-stage world-innovation causal controls."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")


def read(path: Path) -> dict[str, bool]:
    data = json.loads(path.read_text(encoding="utf-8")); rows = {}
    for suite in ("libero_spatial", "libero_object"):
        for task in data[suite]["tasks"]:
            for rollout in task["rollouts"]:
                rows[f"{suite}:task{task['task_id']}:state{rollout['initial_state_index']}"] = bool(rollout["success"])
    return rows


def mcnemar(left, right):
    lo = sum(left[k] and not right[k] for k in left)
    ro = sum(right[k] and not left[k] for k in left); n = lo + ro
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(lo, ro) + 1)) / 2**n)
    return {"world_only": lo, "control_only": ro, "exact_p": p}


def main():
    paths = {
        "context_only": ROOT / "results/phase1351_latent_feedback_closedloop_context_residual_seed20260829/result.json",
        **{
            name: ROOT / f"results/phase1361_world_innovation_{name}_seed20260829/result.json"
            for name in ("world", "world_zeroed", "world_shuffled", "bias_control")
        },
    }
    values = {name: read(path) for name, path in paths.items()}
    keys = set(values["context_only"])
    if len(keys) != 60 or any(set(rows) != keys for rows in values.values()):
        raise ValueError("paired rollout mismatch")
    rates = {name: {"successes": sum(rows.values()), "trials": 60, "rate": sum(rows.values()) / 60} for name, rows in values.items()}
    comparisons = {}
    for control in ("context_only", "world_zeroed", "world_shuffled", "bias_control"):
        comparisons[f"world_vs_{control}"] = {
            "delta_percentage_points": 100 * (rates["world"]["rate"] - rates[control]["rate"]),
            **mcnemar(values["world"], values[control]),
        }
    result = {
        "schema": "ei-wam.phase1361-world-innovation.v1",
        "protocol": {"seed": 20260829, "tasks": 20, "states": [1, 2, 3], "paired_rollouts": 60},
        "rates": rates, "comparisons": comparisons,
    }
    out = ROOT / "results/phase1361_world_innovation_summary.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
