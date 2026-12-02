#!/usr/bin/env python3
"""Strict paired audit of the Phase978 full MT15 reproduction."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper/results")
BASELINE = ROOT / "phase913_rlbench_strict_composite_v28_put_sparse_body"
CANDIDATE = ROOT / "phase978_rlbench_strict_composite_v30_endpoint_timeout120"


def outcomes(root: Path) -> dict[tuple[str, int], tuple[bool, dict]]:
    values = {}
    for path in sorted((root / "closed_loop_gate").glob("*/*.json")):
        for rollout in json.loads(path.read_text()).get("rollouts", []):
            values[(str(rollout["task"]), int(rollout["seed"]))] = (
                bool(rollout["success"]), rollout
            )
    return values


baseline = outcomes(BASELINE)
candidate = outcomes(CANDIDATE)
keys = sorted(set(baseline) & set(candidate))
matching = [
    key
    for key in keys
    if baseline[key][1]["initial_observation_fingerprint"]
    == candidate[key][1]["initial_observation_fingerprint"]
]
gained = [key for key in matching if not baseline[key][0] and candidate[key][0]]
lost = [key for key in matching if baseline[key][0] and not candidate[key][0]]
errors = [key for key in keys if candidate[key][1].get("error") is not None]
baseline_summary = json.loads((BASELINE / "summary.json").read_text())
candidate_summary = json.loads((CANDIDATE / "summary.json").read_text())
baseline_successes = int(baseline_summary["successes"])
candidate_successes = int(candidate_summary["successes"])
task_regressions = [
    task
    for task, result in baseline_summary["per_task"].items()
    if candidate_summary["per_task"][task]["successes"] < result["successes"]
]
accepted = (
    len(keys) == 120
    and len(matching) == 120
    and candidate_successes > baseline_successes
    and bool(gained)
    and not lost
    and not errors
    and not task_regressions
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase978-full-paired-audit.v1",
    "paired_rollouts": len(keys),
    "matching_initial_observation_rollouts": len(matching),
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_matching_task_seeds": [
        {"task": task, "seed": seed} for task, seed in gained
    ],
    "lost_matching_task_seeds": [
        {"task": task, "seed": seed} for task, seed in lost
    ],
    "candidate_error_task_seeds": [
        {"task": task, "seed": seed} for task, seed in errors
    ],
    "task_level_regressions": task_regressions,
    "accepted_as_new_champion": accepted,
}
(CANDIDATE / "paired_champion_audit.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, indent=2))
