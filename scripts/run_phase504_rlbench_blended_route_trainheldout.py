#!/usr/bin/env python3
"""Train-heldout gate for the train-only blended sparse-route metric."""

from __future__ import annotations

import json

import run_phase492_unified_mt15_trainheldout as phase492


runner = phase492.runner
ROOT = runner.ROOT
METRIC = (
    ROOT
    / "results/phase503_rlbench_trainonly_blended_route_metric/metric.pt"
)
TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "open_fridge",
)
runner.OUT = ROOT / "results/phase504_rlbench_blended_route_trainheldout"
runner.TASKS = TASKS
runner.SEEDS = tuple(range(730080, 730090))
runner.PARALLEL = 8
runner.PORT_BASE = 22000
runner.DISPLAY_BASE = 4200
parent_summarize = runner.summarize


def policy_command(task: str, port: int) -> list[str]:
    command = phase492.policy_command(task, port)
    command += ["--trajectory-route-metric-checkpoint", str(METRIC)]
    return command


def summarize() -> None:
    parent_summarize()
    path = runner.OUT / "summary.json"
    summary = json.loads(path.read_text())
    summary.update({
        "schema": "sparseroute-wam.rlbench-phase504-blended-route-trainheldout.v1",
        "candidate": "train-only learned metric blended with original route score",
        "route_metric_checkpoint": str(METRIC),
        "route_metric_selection_split": "five-fold CV within demonstrations 0-79",
        "validation_used": False,
        "sealed_test_used": False,
    })
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


runner.policy_command = policy_command
runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
