#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")


def successes(path: Path) -> tuple[int, int, list[bool]]:
    payload = json.loads(path.read_text())
    rows = [
        rollout
        for suite in payload.values()
        if isinstance(suite, dict) and isinstance(suite.get("tasks"), list)
        for task in suite["tasks"]
        for rollout in task["rollouts"]
    ]
    if not rows:
        raise RuntimeError(f"no rollouts in {path}")
    return sum(bool(row["success"]) for row in rows), len(rows), [bool(row["success"]) for row in rows]


def main() -> None:
    reference_root = ROOT / "results/phase101_libero_closed_loop_retention/baseline_reproduction"
    candidate_root = ROOT / "results/phase1303_unisolated_libero_retention"
    names = ("spatial0", "spatial3", "object1", "object9", "libero10_task5")
    tasks = {}
    for name in names:
        base_s, base_n, base_vec = successes(reference_root / f"{name}.json")
        cand_s, cand_n, cand_vec = successes(candidate_root / f"{name}.json")
        if base_n != cand_n:
            raise RuntimeError(f"trial mismatch for {name}")
        tasks[name] = {
            "baseline_successes": base_s,
            "candidate_successes": cand_s,
            "trials": base_n,
            "delta": cand_s - base_s,
            "regressions": sum(a and not b for a, b in zip(base_vec, cand_vec)),
            "gains": sum((not a) and b for a, b in zip(base_vec, cand_vec)),
        }
    frozen_train = json.loads((ROOT / "results/phase1302_isolation_ablation_isolated/summary.json").read_text())
    unfrozen_train = json.loads((ROOT / "results/phase1302_isolation_ablation_shared_temporal/summary.json").read_text())
    base_total = sum(row["baseline_successes"] for row in tasks.values())
    cand_total = sum(row["candidate_successes"] for row in tasks.values())
    total_trials = sum(row["trials"] for row in tasks.values())
    result = {
        "schema": "sparseroute-wam.phase1303-isolation-ablation.v1",
        "adaptation": {
            "steps": 500, "seed": 20260916,
            "isolated_shared_fingerprint_unchanged": frozen_train["base_fingerprint_unchanged"],
            "unisolated_shared_fingerprint_unchanged": unfrozen_train["base_fingerprint_unchanged"],
            "isolated_best_action_mae": frozen_train["best_normalized_action_mae"],
            "unisolated_best_action_mae": unfrozen_train["best_normalized_action_mae"],
        },
        "libero_retention": {
            "baseline_successes": base_total,
            "unisolated_successes": cand_total,
            "trials": total_trials,
            "delta": cand_total - base_total,
            "tasks": tasks,
        },
        "interpretation_boundary": (
            "The no-isolation control conservatively unfreezes only the shared temporal encoder "
            "during otherwise matched cached-feature ARX5 adaptation."
        ),
    }
    path = ROOT / "results/phase1303_isolation_ablation_summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
