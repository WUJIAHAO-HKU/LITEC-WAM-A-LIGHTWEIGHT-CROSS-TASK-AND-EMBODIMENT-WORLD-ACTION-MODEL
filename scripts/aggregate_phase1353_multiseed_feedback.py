#!/usr/bin/env python3
"""Aggregate the six-seed, parameter-matched latent-feedback ablation."""

from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = tuple(range(20260829, 20260835))


def read(seed: int, mode: str) -> dict[str, bool]:
    path = ROOT / "results" / f"phase1353_feedback_{mode}_seed{seed}" / "result.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for suite in ("libero_spatial", "libero_object"):
        for task in payload[suite]["tasks"]:
            rollout = task["rollouts"][0]
            rows[f"{suite}:task{task['task_id']}"] = bool(rollout["success"])
    return rows


def exact_binomial_two_sided(left_only: int, right_only: int) -> float:
    n = left_only + right_only
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def main() -> None:
    latent = {seed: read(seed, "latent") for seed in SEEDS}
    zero = {seed: read(seed, "zero") for seed in SEEDS}
    if any(set(latent[s]) != set(zero[s]) or len(latent[s]) != 20 for s in SEEDS):
        raise ValueError("paired task set mismatch")
    latent_success = sum(sum(rows.values()) for rows in latent.values())
    zero_success = sum(sum(rows.values()) for rows in zero.values())
    left_only = right_only = 0
    per_seed = []
    for seed in SEEDS:
        l = sum(latent[seed].values())
        z = sum(zero[seed].values())
        per_seed.append({"seed": seed, "latent": l, "context_only": z, "delta": l - z})
        for key in latent[seed]:
            left_only += int(latent[seed][key] and not zero[seed][key])
            right_only += int(zero[seed][key] and not latent[seed][key])
    sign_positive = sum(row["delta"] > 0 for row in per_seed)
    sign_negative = sum(row["delta"] < 0 for row in per_seed)
    result = {
        "schema": "ei-wam.phase1353-multiseed-feedback.v1",
        "protocol": {"seeds": list(SEEDS), "tasks_per_seed": 20, "paired_rollouts": 120},
        "latent_feedback": {"successes": latent_success, "trials": 120, "rate": latent_success / 120},
        "context_only": {"successes": zero_success, "trials": 120, "rate": zero_success / 120},
        "delta_percentage_points": 100.0 * (latent_success - zero_success) / 120,
        "discordant": {"latent_only": left_only, "context_only_only": right_only},
        "paired_exact_mcnemar_p": exact_binomial_two_sided(left_only, right_only),
        "per_seed": per_seed,
        "seed_sign_test_p": exact_binomial_two_sided(sign_positive, sign_negative),
    }
    output = ROOT / "results" / "phase1353_multiseed_feedback_summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
