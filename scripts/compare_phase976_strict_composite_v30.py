#!/usr/bin/env python3
"""No-regression paired audit of Phase976 against the 97/120 champion."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper/results")
BASELINE = ROOT / "phase913_rlbench_strict_composite_v28_put_sparse_body"
CANDIDATE = ROOT / "phase976_rlbench_strict_composite_v30_forward_ridge"


def outcomes(root: Path) -> dict[tuple[str, int], tuple[bool, dict]]:
    values = {}
    for path in sorted((root / "closed_loop_gate").glob("*/*.json")):
        payload = json.loads(path.read_text())
        for rollout in payload.get("rollouts", []):
            key = (str(rollout["task"]), int(rollout["seed"]))
            values[key] = (bool(rollout["success"]), rollout)
    return values


baseline = outcomes(BASELINE)
candidate = outcomes(CANDIDATE)
keys = sorted(set(baseline) & set(candidate))
fingerprints_match = [
    baseline[key][1]["initial_observation_fingerprint"]
    == candidate[key][1]["initial_observation_fingerprint"]
    for key in keys
]
baseline_successes = sum(baseline[key][0] for key in keys)
candidate_successes = sum(candidate[key][0] for key in keys)
gained = [key for key in keys if not baseline[key][0] and candidate[key][0]]
lost = [key for key in keys if baseline[key][0] and not candidate[key][0]]
errors = [key for key in keys if candidate[key][1].get("error") is not None]
accepted = (
    len(keys) == 120
    and all(fingerprints_match)
    and candidate_successes > baseline_successes
    and bool(gained)
    and not lost
    and not errors
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase976-full-paired-audit.v1",
    "paired_rollouts": len(keys),
    "all_initial_observation_fingerprints_match": all(fingerprints_match),
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_task_seeds": [{"task": task, "seed": seed} for task, seed in gained],
    "lost_task_seeds": [{"task": task, "seed": seed} for task, seed in lost],
    "candidate_error_task_seeds": [
        {"task": task, "seed": seed} for task, seed in errors
    ],
    "accepted_as_new_champion": accepted,
}
(CANDIDATE / "paired_champion_audit.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, indent=2))
