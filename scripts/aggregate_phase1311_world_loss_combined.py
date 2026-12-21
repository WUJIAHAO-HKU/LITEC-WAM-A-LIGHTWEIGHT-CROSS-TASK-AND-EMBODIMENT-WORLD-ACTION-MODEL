#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = tuple(range(20260829, 20260835))
BLOCKS = (
    ("phase1310_world_loss_generalization", (1, 2, 3, 4)),
    ("phase1311_world_loss_generalization", (5, 6, 7, 8, 9)),
)


def flatten(path: Path, expected: int) -> list[dict]:
    payload = json.loads(path.read_text())
    rows = [r for suite in ("libero_spatial", "libero_object")
            for task in payload[suite]["tasks"] for r in task["rollouts"]]
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} rows in {path}, found {len(rows)}")
    return rows


def exact_sign_flip(values: list[int]) -> float:
    observed = abs(sum(values))
    return sum(abs(sum(v if mask & (1 << i) else -v for i, v in enumerate(values))) >= observed
               for mask in range(1 << len(values))) / (1 << len(values))


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / (2**n))


def key(row: dict) -> tuple[str, int, int]:
    return row["suite"], int(row["task_id"]), int(row["initial_state_index"])


def main() -> None:
    per_seed, joint_all, no_world_all = [], [], []
    task_counts = defaultdict(lambda: [0, 0, 0])
    for seed in SEEDS:
        joint_seed, no_world_seed = [], []
        for tag, states in BLOCKS:
            expected = 20 * len(states)
            joint_seed += flatten(ROOT / "results" / f"{tag}_world_joint_seed{seed}" / "result.json", expected)
            no_world_seed += flatten(ROOT / "results" / f"{tag}_no_world_loss_seed{seed}" / "result.json", expected)
        joint_map, no_world_map = ({key(r): bool(r["success"]) for r in rows}
                                   for rows in (joint_seed, no_world_seed))
        if joint_map.keys() != no_world_map.keys() or len(joint_map) != 180:
            raise RuntimeError(f"pairing mismatch for seed {seed}")
        jvec = [joint_map[k] for k in sorted(joint_map)]
        nvec = [no_world_map[k] for k in sorted(joint_map)]
        per_seed.append({"seed": seed, "world_joint": sum(jvec),
                         "no_world_loss": sum(nvec), "delta": sum(jvec) - sum(nvec)})
        joint_all += jvec
        no_world_all += nvec
        for k in sorted(joint_map):
            name = f"{k[0]}:task{k[1]}"
            task_counts[name][0] += int(joint_map[k])
            task_counts[name][1] += int(no_world_map[k])
            task_counts[name][2] += 1
    joint_only = sum(a and not b for a, b in zip(joint_all, no_world_all))
    no_world_only = sum(b and not a for a, b in zip(joint_all, no_world_all))
    deltas = [r["delta"] for r in per_seed]
    result = {
        "schema": "sparseroute-wam.phase1311-world-loss-generalization-combined.v1",
        "protocol": {"tasks": 20, "initial_state_indices": list(range(1, 10)),
                     "seeds": list(SEEDS), "paired_rollouts": len(joint_all),
                     "max_steps": 300, "deterministic_inference": True},
        "world_joint": {"successes": sum(joint_all), "trials": len(joint_all),
                        "rate": sum(joint_all) / len(joint_all)},
        "no_world_loss": {"successes": sum(no_world_all), "trials": len(no_world_all),
                          "rate": sum(no_world_all) / len(no_world_all)},
        "delta_percentage_points": 100 * (sum(joint_all) - sum(no_world_all)) / len(joint_all),
        "per_seed": per_seed,
        "paired_exact_sign_flip_p": exact_sign_flip(deltas),
        "discordant": {"world_joint_only": joint_only, "no_world_loss_only": no_world_only},
        "paired_exact_mcnemar_p": exact_mcnemar(joint_only, no_world_only),
        "per_task": {name: {"world_joint": v[0], "no_world_loss": v[1],
                            "trials": v[2], "delta": v[0] - v[1]}
                     for name, v in sorted(task_counts.items())},
    }
    out = ROOT / "results/phase1311_world_loss_generalization_combined_summary.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
