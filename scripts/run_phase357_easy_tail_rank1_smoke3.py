#!/usr/bin/env python3
"""Test second-ranked routes on the three remaining easy-tail failures."""

from __future__ import annotations

import json

import run_phase245_champion6_trainheldout as base


OUT = base.ROOT / "results/phase357_rlbench_easy_tail_rank1_smoke3"
JOBS = (
    ("toilet_seat_up", 730081),
    ("toilet_seat_up", 730083),
    ("pick_and_lift", 730082),
)
RANK = 1
base.OUT = OUT
base.PARALLEL = 3
base.PORT_BASE = 19180
base.DISPLAY_BASE = 2330
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-rank", str(RANK)
    ]


base.policy_command = policy_command


def main() -> None:
    base.evaluate_batch(list(JOBS), 0)
    incomplete = [job for job in JOBS if not base.valid(base.result_path(*job))]
    if incomplete:
        raise RuntimeError(f"incomplete or infrastructure-error trials: {incomplete}")
    rows = []
    for task, seed in JOBS:
        rows.extend(json.loads(base.result_path(task, seed).read_text())["rollouts"])
    summary = {
        "schema": "sparseroute-wam.rlbench-easy-tail-rank-smoke.v1",
        "selection_split": "trainheldout",
        "training_demo_seeds": [730000, 730079],
        "validation_used": False,
        "sealed_test_used": False,
        "rank": RANK,
        "successes": sum(bool(row["success"]) for row in rows),
        "trials": len(rows),
        "rollouts": [
            {
                "task": row["task"],
                "seed": row["seed"],
                "success": bool(row["success"]),
                "steps": row["steps"],
                "error": row["error"],
            }
            for row in rows
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
