#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = (20260834, 20260835, 20260836, 20260837)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
VARIANTS = {
    "baseline": "phase9_closedloop_baseline_w0p02_h776_seed{seed}_state0",
    "action_route_w0p02": "phase9_closedloop_action_route_w0p02_h776_seed{seed}_state0",
    "action_route_w0p05": "phase9_closedloop_action_route_w0p05_h776_seed{seed}_state0",
}

def collect(pattern: str) -> dict[str, object]:
    runs = []
    suites = defaultdict(lambda: [0, 0])
    for seed in SEEDS:
        path = ROOT / "results" / pattern.format(seed=seed) / "result.json"
        document = json.loads(path.read_text())
        if document["run"]["progress"]["status"] != "completed":
            raise RuntimeError(f"incomplete: {path}")
        success = trials = 0
        for suite in SUITES:
            for task in document[suite]["tasks"]:
                for rollout in task["rollouts"]:
                    value = int(bool(rollout["success"]))
                    success += value; trials += 1
                    suites[suite][0] += value; suites[suite][1] += 1
        runs.append({"seed": seed, "successes": success, "trials": trials,
                     "success_rate": success / trials})
    return {
        "runs": runs,
        "pooled_successes": sum(row["successes"] for row in runs),
        "pooled_trials": sum(row["trials"] for row in runs),
        "pooled_success_rate": (
            sum(row["successes"] for row in runs) /
            sum(row["trials"] for row in runs)
        ),
        "suite_success_rates": {
            suite: value[0] / value[1] for suite, value in sorted(suites.items())
        },
    }

result = {
    "schema": "sparseroute-wam.phase9-four-suite-controlled-comparison.v1",
    "protocol": {"suites": SUITES, "seeds": SEEDS, "state": 0,
                 "trials_per_task": 1, "tasks_per_suite": 10},
    "variants": {name: collect(pattern) for name, pattern in VARIANTS.items()},
}
baseline = result["variants"]["baseline"]
result["paired_differences"] = {
    name: [
        candidate["success_rate"] - control["success_rate"]
        for candidate, control in zip(result["variants"][name]["runs"], baseline["runs"])
    ]
    for name in ("action_route_w0p02", "action_route_w0p05")
}
output = ROOT / "results" / "phase9_four_suite_controlled_comparison.json"
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({name: row["pooled_success_rate"] for name, row in result["variants"].items()}, sort_keys=True))
