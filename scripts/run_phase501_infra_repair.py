#!/usr/bin/env python3
"""Repair only infrastructure timeouts from the sealed MT15_V1 evaluation.

Raw sealed-test outputs are immutable.  Each timeout is replayed once with the
same frozen policy, seed, and 60 s environment-step timeout at lower
concurrency, and is written to a separate directory for transparent merging.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RAW = ROOT / "results/phase501_rlbench_unified_mt15_sealed_test/sealed_test"
OUT = ROOT / "results/phase501_rlbench_unified_mt15_sealed_test/infrastructure_repair"
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase501_unified_mt15_sealed_test as sealed  # noqa: E402


runner = sealed.runner
runner.OUT = OUT
runner.PARALLEL = 2
runner.PORT_BASE = 25000
runner.DISPLAY_BASE = 4800


def raw_result_path(task: str, seed: int) -> Path:
    return RAW / f"{task}_seed{seed}" / f"{task}.json"


def repair_result_path(task: str, seed: int) -> Path:
    return OUT / f"{task}_seed{seed}" / f"{task}.json"


def read_rollout(path: Path) -> dict:
    rows = json.loads(path.read_text()).get("rollouts", [])
    if len(rows) != 1:
        raise ValueError(f"expected exactly one rollout in {path}")
    return rows[0]


def is_infrastructure_timeout(row: dict) -> bool:
    return str(row.get("error") or "").startswith("EnvironmentStepTimeoutError:")


def completed_repair(path: Path) -> bool:
    try:
        return not is_infrastructure_timeout(read_rollout(path))
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def timeout_jobs() -> list[tuple[str, int]]:
    jobs = []
    for task in runner.TASKS:
        for seed in runner.SEEDS:
            row = read_rollout(raw_result_path(task, seed))
            if is_infrastructure_timeout(row):
                jobs.append((task, seed))
    return jobs


def main() -> None:
    jobs = timeout_jobs()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "sparseroute-wam.rlbench-mt15-v1-infrastructure-repair.v1",
        "raw_results": str(RAW),
        "repair_results": str(OUT),
        "frozen_adapter": str(runner.ADAPTER),
        "same_seed": True,
        "environment_step_timeout_seconds": 60,
        "parallelism": runner.PARALLEL,
        "jobs": [{"task": task, "seed": seed} for task, seed in jobs],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    runner.result_path = repair_result_path
    runner.valid = completed_repair
    for start in range(0, len(jobs), runner.PARALLEL):
        runner.evaluate_batch(jobs[start : start + runner.PARALLEL], start // runner.PARALLEL)

    unresolved = [
        (task, seed) for task, seed in jobs
        if not completed_repair(repair_result_path(task, seed))
    ]
    report = {
        **manifest,
        "completed": len(jobs) - len(unresolved),
        "unresolved": [{"task": task, "seed": seed} for task, seed in unresolved],
    }
    (OUT / "repair_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if unresolved:
        raise RuntimeError(f"unresolved infrastructure timeouts: {unresolved}")


if __name__ == "__main__":
    main()
