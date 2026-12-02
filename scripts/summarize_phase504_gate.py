#!/usr/bin/env python3
"""Produce a leakage-safe decision for the Phase504 train-heldout gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RAW = ROOT / "results/phase504_rlbench_blended_route_trainheldout/trainheldout"
BASELINE = ROOT / "results/phase492_rlbench_unified_mt15_trainheldout/summary.json"
METRIC = ROOT / "results/phase503_rlbench_trainonly_blended_route_metric/metric.pt"
OUT = ROOT / "results/phase504_rlbench_blended_route_trainheldout/gate_summary.json"
TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_fridge",
)
SEEDS = tuple(range(730080, 730090))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row(task: str, seed: int) -> dict:
    path = RAW / f"{task}_seed{seed}" / f"{task}.json"
    rows = json.loads(path.read_text()).get("rollouts", [])
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one rollout in {path}")
    return rows[0]


def main() -> None:
    baseline = json.loads(BASELINE.read_text())["per_task"]
    per_task = {}
    for task in TASKS:
        rows = [row(task, seed) for seed in SEEDS]
        infrastructure = [
            seed for seed, value in zip(SEEDS, rows)
            if str(value.get("error") or "").startswith("EnvironmentStepTimeoutError:")
        ]
        policy_errors = [
            {"seed": seed, "error": value.get("error")}
            for seed, value in zip(SEEDS, rows)
            if value.get("error") and seed not in infrastructure
        ]
        successes = sum(bool(value.get("success")) for value in rows)
        lower = successes
        upper = successes + len(infrastructure)
        baseline_successes = int(baseline[task]["successes"])
        per_task[task] = {
            "successes": successes,
            "trials": len(rows),
            "infrastructure_timeouts": infrastructure,
            "policy_errors": policy_errors,
            "success_lower_bound": lower / len(rows),
            "success_upper_bound_if_all_infrastructure_repaired": upper / len(rows),
            "baseline_successes": baseline_successes,
            "strict_improvement_possible": upper > baseline_successes,
            "decision": "reject" if upper <= baseline_successes else "undetermined",
        }
    if any(value["decision"] != "reject" for value in per_task.values()):
        raise RuntimeError("gate decision is not fully determined")
    report = {
        "schema": "sparseroute-wam.rlbench-phase504-trainheldout-gate.v1",
        "selection_split": "trainheldout",
        "training_demo_episode_indices": [0, 79],
        "rollout_seeds": [730080, 730089],
        "validation_used": False,
        "sealed_test_used": False,
        "raw_results": str(RAW),
        "baseline_summary": str(BASELINE),
        "route_metric_checkpoint": str(METRIC),
        "route_metric_sha256": sha256(METRIC),
        "per_task": per_task,
        "overall_decision": "reject_candidate",
        "new_sealed_test_authorized": False,
        "reason": (
            "No task can strictly exceed its Phase492 train-heldout success count, "
            "even under the optimistic assumption that every infrastructure timeout succeeds."
        ),
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
