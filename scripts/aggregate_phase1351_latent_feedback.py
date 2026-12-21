#!/usr/bin/env python3
"""Aggregate paired closed-loop causal controls for latent feedback."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
VARIANTS = (
    "baseline",
    "context_residual",
    "latent_feedback",
    "latent_zeroed",
    "latent_shuffled",
)


def outcomes(path: Path) -> dict[str, bool]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for suite in ("libero_spatial", "libero_object"):
        for task in payload[suite]["tasks"]:
            for rollout in task["rollouts"]:
                key = f"{suite}:task{task['task_id']}:state{rollout['initial_state_index']}"
                rows[key] = bool(rollout["success"])
    return rows


def exact_mcnemar(left: dict[str, bool], right: dict[str, bool]) -> dict:
    left_only = sum(left[key] and not right[key] for key in left)
    right_only = sum(right[key] and not left[key] for key in left)
    discordant = left_only + right_only
    if discordant == 0:
        p = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1))
        p = min(1.0, 2.0 * tail / (2 ** discordant))
    return {"left_only": left_only, "right_only": right_only, "exact_p": p}


def main() -> None:
    values = {
        variant: outcomes(
            ROOT / "results" / f"phase1351_latent_feedback_closedloop_{variant}_seed20260829" / "result.json"
        )
        for variant in VARIANTS
    }
    keys = set(values["baseline"])
    if any(set(rows) != keys for rows in values.values()):
        raise ValueError("paired rollout keys differ")
    rates = {
        variant: {
            "successes": sum(rows.values()),
            "trials": len(rows),
            "rate": sum(rows.values()) / len(rows),
        }
        for variant, rows in values.items()
    }
    comparisons = {}
    for control in ("baseline", "context_residual", "latent_zeroed", "latent_shuffled"):
        paired = exact_mcnemar(values["latent_feedback"], values[control])
        comparisons[f"latent_feedback_vs_{control}"] = {
            "delta_percentage_points": 100.0 * (
                rates["latent_feedback"]["rate"] - rates[control]["rate"]
            ),
            **paired,
        }
    per_task = {}
    for key in sorted(keys):
        task = key.rsplit(":state", 1)[0]
        row = per_task.setdefault(task, {variant: 0 for variant in VARIANTS})
        for variant in VARIANTS:
            row[variant] += int(values[variant][key])
    result = {
        "schema": "ei-wam.phase1351-latent-feedback-closedloop.v1",
        "protocol": {
            "seed": 20260829,
            "tasks": 20,
            "initial_state_indices": [1, 2, 3],
            "paired_trials": len(keys),
            "max_steps": 300,
        },
        "rates": rates,
        "comparisons": comparisons,
        "per_task_successes_out_of_3": per_task,
    }
    output = ROOT / "results" / "phase1351_latent_feedback_closedloop_summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
