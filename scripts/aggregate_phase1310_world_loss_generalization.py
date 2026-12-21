#!/usr/bin/env python3
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = tuple(range(20260829, 20260835))


def flatten(path: Path) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = [
        rollout
        for suite_name in ("libero_spatial", "libero_object")
        for task in payload[suite_name]["tasks"]
        for rollout in task["rollouts"]
    ]
    if len(rows) != 80:
        raise RuntimeError(f"expected 80 rollouts in {path}, found {len(rows)}")
    return rows


def exact_sign_flip(values: list[int]) -> float:
    observed = abs(sum(values))
    return sum(
        abs(sum(v if mask & (1 << i) else -v for i, v in enumerate(values))) >= observed
        for mask in range(1 << len(values))
    ) / (1 << len(values))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    per_seed = []
    joint_all, no_world_all = [], []
    for seed in SEEDS:
        joint = flatten(ROOT / "results" / f"phase1310_world_loss_generalization_world_joint_seed{seed}" / "result.json")
        no_world = flatten(ROOT / "results" / f"phase1310_world_loss_generalization_no_world_loss_seed{seed}" / "result.json")
        joint_vec = [bool(r["success"]) for r in joint]
        no_world_vec = [bool(r["success"]) for r in no_world]
        per_seed.append({
            "seed": seed,
            "world_joint": sum(joint_vec),
            "no_world_loss": sum(no_world_vec),
            "delta": sum(joint_vec) - sum(no_world_vec),
        })
        joint_all.extend(joint_vec)
        no_world_all.extend(no_world_vec)
    joint_only = sum(a and not b for a, b in zip(joint_all, no_world_all))
    no_world_only = sum(b and not a for a, b in zip(joint_all, no_world_all))
    deltas = [row["delta"] for row in per_seed]
    result = {
        "schema": "sparseroute-wam.phase1310-world-loss-generalization.v1",
        "protocol": {
            "suites": ["libero_spatial", "libero_object"],
            "tasks": 20,
            "initial_state_indices": [1, 2, 3, 4],
            "seeds": list(SEEDS),
            "paired_rollouts": 480,
            "max_steps": 300,
            "deterministic_inference": True,
        },
        "world_joint": {"successes": sum(joint_all), "trials": len(joint_all), "rate": sum(joint_all) / len(joint_all)},
        "no_world_loss": {"successes": sum(no_world_all), "trials": len(no_world_all), "rate": sum(no_world_all) / len(no_world_all)},
        "delta_percentage_points": 100 * (sum(joint_all) - sum(no_world_all)) / len(joint_all),
        "per_seed": per_seed,
        "paired_exact_sign_flip_p": exact_sign_flip(deltas),
        "discordant": {"world_joint_only": joint_only, "no_world_loss_only": no_world_only},
        "paired_exact_mcnemar_p": exact_mcnemar(joint_only, no_world_only),
    }
    out = ROOT / "results/phase1310_world_loss_generalization_summary.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
