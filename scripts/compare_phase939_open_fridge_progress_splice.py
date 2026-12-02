#!/usr/bin/env python3
"""Summarize the paired fixed-state Phase939 selection experiment."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase939_rlbench_open_fridge_progress_splice_selection"
)


def outcomes(name: str) -> dict[int, tuple[bool, dict]]:
    values = {}
    for path in sorted((ROOT / name / "closed_loop_gate").glob(
        "open_fridge_seed*/open_fridge.json"
    )):
        result = json.loads(path.read_text())
        for rollout in result["rollouts"]:
            values[int(rollout["seed"])] = (bool(rollout["success"]), rollout)
    return values


baseline = outcomes("baseline")
candidate = outcomes("progress_splice")
seeds = sorted(set(baseline) & set(candidate))
fingerprint_matches = []
for seed in seeds:
    left = baseline[seed][1]["initial_observation_fingerprint"]
    right = candidate[seed][1]["initial_observation_fingerprint"]
    fingerprint_matches.append(left == right)

baseline_successes = sum(baseline[seed][0] for seed in seeds)
candidate_successes = sum(candidate[seed][0] for seed in seeds)
gained = [seed for seed in seeds if not baseline[seed][0] and candidate[seed][0]]
lost = [seed for seed in seeds if baseline[seed][0] and not candidate[seed][0]]
errors = [seed for seed in seeds if candidate[seed][1].get("error") is not None]
accepted = (
    len(seeds) == 8
    and all(fingerprint_matches)
    and candidate_successes > baseline_successes
    and not lost
    and not errors
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase939-progress-splice-paired.v1",
    "paired_seeds": seeds,
    "all_initial_observation_fingerprints_match": all(fingerprint_matches),
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_seeds": gained,
    "lost_seeds": lost,
    "candidate_error_seeds": errors,
    "accepted_for_development_gate": accepted,
}
(ROOT / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
