#!/usr/bin/env python3
"""Compare Phase940 candidate with the fixed-state Phase897 gate baseline."""

from __future__ import annotations

import json
from pathlib import Path


PAPER = Path("/root/blockdata/SparseRoute-WAM-Paper")
BASELINE = PAPER / "results/phase897_rlbench_open_fridge_fixed_baseline"
CANDIDATE = PAPER / "results/phase940_rlbench_open_fridge_progress_splice_gate"


def outcomes(root: Path) -> dict[int, tuple[bool, dict]]:
    values = {}
    for path in sorted((root / "closed_loop_gate").glob(
        "open_fridge_seed*/open_fridge.json"
    )):
        for rollout in json.loads(path.read_text())["rollouts"]:
            values[int(rollout["seed"])] = (bool(rollout["success"]), rollout)
    return values


baseline = outcomes(BASELINE)
candidate = outcomes(CANDIDATE)
seeds = sorted(set(baseline) & set(candidate))
fingerprint_matches = [
    baseline[seed][1]["initial_observation_fingerprint"]
    == candidate[seed][1]["initial_observation_fingerprint"]
    for seed in seeds
]
baseline_successes = sum(baseline[seed][0] for seed in seeds)
candidate_successes = sum(candidate[seed][0] for seed in seeds)
gained = [seed for seed in seeds if not baseline[seed][0] and candidate[seed][0]]
lost = [seed for seed in seeds if baseline[seed][0] and not candidate[seed][0]]
accepted = (
    len(seeds) == 8
    and all(fingerprint_matches)
    and candidate_successes > baseline_successes
    and not lost
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase940-progress-splice-gate-paired.v1",
    "paired_seeds": seeds,
    "all_initial_observation_fingerprints_match": all(fingerprint_matches),
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_seeds": gained,
    "lost_seeds": lost,
    "accepted_for_full_mt15_regression": accepted,
}
(CANDIDATE / "paired_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
