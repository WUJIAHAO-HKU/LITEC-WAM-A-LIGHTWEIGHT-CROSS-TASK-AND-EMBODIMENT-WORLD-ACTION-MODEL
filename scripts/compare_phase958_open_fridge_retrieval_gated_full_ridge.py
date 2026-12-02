#!/usr/bin/env python3
"""Compare Phase958 retrieval-gated ridge with the Phase939 baseline."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase939_rlbench_open_fridge_progress_splice_selection"
)
CANDIDATE = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase958_rlbench_open_fridge_retrieval_gated_full_ridge_selection"
)


def outcomes(root: Path) -> dict[int, tuple[bool, dict]]:
    values = {}
    for path in sorted((root / "closed_loop_gate").glob(
        "open_fridge_seed*/open_fridge.json"
    )):
        for rollout in json.loads(path.read_text())["rollouts"]:
            values[int(rollout["seed"])] = (bool(rollout["success"]), rollout)
    return values


baseline = outcomes(ROOT / "baseline")
candidate = outcomes(CANDIDATE)
seeds = sorted(set(baseline) & set(candidate))
fingerprints_match = [
    baseline[seed][1]["initial_observation_fingerprint"]
    == candidate[seed][1]["initial_observation_fingerprint"]
    for seed in seeds
]
baseline_successes = sum(baseline[seed][0] for seed in seeds)
candidate_successes = sum(candidate[seed][0] for seed in seeds)
gained = [seed for seed in seeds if not baseline[seed][0] and candidate[seed][0]]
lost = [seed for seed in seeds if baseline[seed][0] and not candidate[seed][0]]
errors = [
    seed for seed in seeds if candidate[seed][1].get("error") is not None
]
accepted = (
    len(seeds) == 8
    and all(fingerprints_match)
    and candidate_successes > baseline_successes
    and not lost
    and not errors
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase958-retrieval-gated-ridge-paired.v1",
    "paired_seeds": seeds,
    "all_initial_observation_fingerprints_match": all(fingerprints_match),
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_seeds": gained,
    "lost_seeds": lost,
    "candidate_error_seeds": errors,
    "accepted_for_development_gate": accepted,
}
(CANDIDATE / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
