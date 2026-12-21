#!/usr/bin/env python3
"""Try the bounded top-3 route chain on two ToiletSeatUp failures."""

from __future__ import annotations

import json

import run_phase245_champion6_trainheldout as base


OUT = base.ROOT / "results/phase359_rlbench_toilet_up_rank2_chain_smoke2"
JOBS = (("toilet_seat_up", 730081), ("toilet_seat_up", 730083))
base.OUT = OUT
base.PARALLEL = 2
base.PORT_BASE = 19200
base.DISPLAY_BASE = 2350
_base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return _base_policy_command(task, port) + [
        "--trajectory-route-alternate-after", "12",
        "--trajectory-route-max-candidates", "3",
    ]


base.policy_command = policy_command


def main() -> None:
    base.evaluate_batch(list(JOBS), 0)
    incomplete = [job for job in JOBS if not base.valid(base.result_path(*job))]
    if incomplete:
        raise RuntimeError(f"incomplete or infrastructure-error trials: {incomplete}")
    rows = [
        json.loads(base.result_path(task, seed).read_text())["rollouts"][0]
        for task, seed in JOBS
    ]
    summary = {
        "schema": "sparseroute-wam.rlbench-toilet-up-rank2-chain-smoke.v1",
        "selection_split": "trainheldout",
        "training_demo_seeds": [730000, 730079],
        "validation_used": False,
        "sealed_test_used": False,
        "successes": sum(bool(row["success"]) for row in rows),
        "trials": len(rows),
        "rollouts": [
            {key: row[key] for key in ("task", "seed", "success", "steps", "error")}
            for row in rows
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
