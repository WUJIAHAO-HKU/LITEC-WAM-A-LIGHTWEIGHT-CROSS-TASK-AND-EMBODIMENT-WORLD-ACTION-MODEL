#!/usr/bin/env python3
"""One-shot sealed MT15_V1 evaluation of the frozen unified EI-WAM policy."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase492_unified_mt15_trainheldout as frozen  # noqa: E402


runner = frozen.runner
runner.OUT = ROOT / "results/phase501_rlbench_unified_mt15_sealed_test"
runner.SEEDS = tuple(range(750000, 750100))
runner.PARALLEL = 8
runner.PORT_BASE = 23000
runner.DISPLAY_BASE = 4600


def result_path(task: str, seed: int) -> Path:
    return runner.OUT / "sealed_test" / f"{task}_seed{seed}" / f"{task}.json"


def summarize() -> None:
    per_task = {}
    total_success = 0
    for task in runner.TASKS:
        rows = []
        for seed in runner.SEEDS:
            rows.extend(json.loads(result_path(task, seed).read_text())["rollouts"])
        successes = sum(bool(row["success"]) for row in rows)
        total_success += successes
        per_task[task] = {
            "successes": successes,
            "trials": len(rows),
            "rate": successes / len(rows),
        }
    summary = {
        "schema": "sparseroute-wam.rlbench-mt15-v1-sealed-test.v1",
        "selection_split": "sealed_test",
        "training_demo_seeds": [730000, 730079],
        "trainheldout_selection_seeds": [730080, 730089],
        "sealed_test_seeds": [750000, 750099],
        "validation_used": False,
        "sealed_test_used": True,
        "post_test_tuning_allowed": False,
        "adapter": str(runner.ADAPTER),
        "frozen_policy_script": str(ROOT / "scripts/run_phase492_unified_mt15_trainheldout.py"),
        "successes": total_success,
        "trials": len(runner.TASKS) * len(runner.SEEDS),
        "macro_success_rate": sum(x["rate"] for x in per_task.values()) / len(per_task),
        "per_task": per_task,
    }
    runner.OUT.mkdir(parents=True, exist_ok=True)
    (runner.OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


runner.result_path = result_path
runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
