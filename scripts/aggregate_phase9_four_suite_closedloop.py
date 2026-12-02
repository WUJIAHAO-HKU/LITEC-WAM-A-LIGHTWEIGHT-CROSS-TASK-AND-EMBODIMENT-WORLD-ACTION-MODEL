#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = (20260834, 20260835, 20260836, 20260837)
WEIGHTS = ("0p02", "0p05")

summary: dict[str, object] = {
    "schema": "sparseroute-wam.phase9-four-suite-closedloop.v1",
    "protocol": {
        "suites": ["libero_spatial", "libero_object", "libero_goal", "libero_10"],
        "initial_state_indices": [0],
        "trials_per_task": 1,
        "tasks_per_suite": 10,
        "max_steps": 300,
    },
    "weights": {},
}
for weight in WEIGHTS:
    runs = []
    suite_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    task_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for seed in SEEDS:
        root = ROOT / "results" / f"phase9_closedloop_action_route_w{weight}_h776_seed{seed}_state0"
        document = json.loads((root / "result.json").read_text())
        if document["run"]["progress"]["status"] != "completed":
            raise RuntimeError(f"incomplete run: {root}")
        successes = trials = 0
        per_suite = {}
        for suite in summary["protocol"]["suites"]:
            suite_successes = suite_trials = 0
            for task in document[suite]["tasks"]:
                for rollout in task["rollouts"]:
                    success = int(bool(rollout["success"]))
                    suite_successes += success
                    suite_trials += 1
                    key = f"{suite}/task_{int(task['task_id']):02d}"
                    task_totals[key][0] += success
                    task_totals[key][1] += 1
            suite_totals[suite][0] += suite_successes
            suite_totals[suite][1] += suite_trials
            successes += suite_successes
            trials += suite_trials
            per_suite[suite] = {"successes": suite_successes, "trials": suite_trials}
        runs.append({"seed": seed, "successes": successes, "trials": trials,
                     "success_rate": successes / trials, "suites": per_suite})
    pooled_successes = sum(run["successes"] for run in runs)
    pooled_trials = sum(run["trials"] for run in runs)
    summary["weights"][weight] = {
        "runs": runs,
        "pooled_successes": pooled_successes,
        "pooled_trials": pooled_trials,
        "pooled_success_rate": pooled_successes / pooled_trials,
        "suite_success_rates": {
            suite: values[0] / values[1] for suite, values in sorted(suite_totals.items())
        },
        "task_success_rates": {
            task: values[0] / values[1] for task, values in sorted(task_totals.items())
        },
    }

output = ROOT / "results" / "phase9_four_suite_closedloop_summary.json"
output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
print(json.dumps({
    weight: {
        "successes": row["pooled_successes"],
        "trials": row["pooled_trials"],
        "rate": row["pooled_success_rate"],
    }
    for weight, row in summary["weights"].items()
}, sort_keys=True))
