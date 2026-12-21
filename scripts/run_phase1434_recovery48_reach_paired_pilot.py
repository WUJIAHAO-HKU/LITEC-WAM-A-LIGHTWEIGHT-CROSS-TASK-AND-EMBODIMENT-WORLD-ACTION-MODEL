#!/usr/bin/env python3
"""Two-seed paired closed-loop pilot for the train-only recovery adapter."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner
TASK = "reach_target"
SEEDS = (730072, 730074)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port-base", type=int, default=50500)
    parser.add_argument("--display-base", type=int, default=9905)
    args = parser.parse_args()
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(TASK, seed) for seed in SEEDS]
    for index, job in enumerate(jobs):
        runner.evaluate_batch(
            [job], index, args.adapter.resolve(), args.out.resolve(),
            args.port_base + index, args.display_base + index,
        )
    rows = []
    for _, seed in jobs:
        path = runner.result_path(args.out, TASK, seed)
        if not runner.valid(path):
            raise RuntimeError(f"incomplete paired pilot: {path}")
        rows.extend(json.loads(path.read_text())["rollouts"])
    summary = {
        "schema": "sparseroute-wam.rlbench-phase1434-recovery48-paired-pilot.v1",
        "task": TASK, "seeds": list(SEEDS), "trials": len(rows),
        "successes": sum(bool(row["success"]) for row in rows),
        "errors": sum(row.get("error") is not None for row in rows),
        "adapter": str(args.adapter.resolve()),
        "training_source": "train-only expert recovery from perturbations",
        "trajectory_route_enabled": False,
        "task_specific_corrections_enabled": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
