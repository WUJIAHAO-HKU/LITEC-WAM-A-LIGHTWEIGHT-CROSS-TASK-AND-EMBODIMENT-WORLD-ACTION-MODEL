#!/usr/bin/env python3
"""Strict paired audit for the SlideCabinet cursor-stall recovery gate."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper/results")
BASELINE = ROOT / "phase978_rlbench_strict_composite_v30_endpoint_timeout120"
CANDIDATE = ROOT / "phase982_rlbench_slide52_cursor_recovery"
TASK = "slide_cabinet_open"


def outcomes(root: Path) -> dict[int, tuple[bool, dict]]:
    values = {}
    pattern = f"{TASK}_seed*/{TASK}.json"
    for path in sorted((root / "closed_loop_gate").glob(pattern)):
        for rollout in json.loads(path.read_text())["rollouts"]:
            values[int(rollout["seed"])] = (bool(rollout["success"]), rollout)
    return values


def recovery_observed(seed: int) -> bool:
    return any(
        "observation-progress stall activated next train-only route"
        in path.read_text(errors="replace")
        for path in (CANDIDATE / "policy_logs").glob(f"*seed{seed}.log")
    )


baseline = outcomes(BASELINE)
candidate = outcomes(CANDIDATE)
seeds = sorted(set(baseline) & set(candidate))
fingerprints_match = all(
    baseline[seed][1]["initial_observation_fingerprint"]
    == candidate[seed][1]["initial_observation_fingerprint"]
    for seed in seeds
)
baseline_successes = sum(baseline[seed][0] for seed in seeds)
candidate_successes = sum(candidate[seed][0] for seed in seeds)
gained = [seed for seed in seeds if not baseline[seed][0] and candidate[seed][0]]
lost = [seed for seed in seeds if baseline[seed][0] and not candidate[seed][0]]
errors = [seed for seed in seeds if candidate[seed][1].get("error") is not None]
recovery_seeds = [seed for seed in seeds if recovery_observed(seed)]
causal_gained = [seed for seed in gained if seed in recovery_seeds]
accepted = (
    len(seeds) == 8
    and fingerprints_match
    and candidate_successes > baseline_successes
    and bool(causal_gained)
    and not lost
    and not errors
)
summary = {
    "schema": "sparseroute-wam.rlbench-phase982-slide-cursor-stall-paired.v1",
    "paired_seeds": seeds,
    "all_initial_observation_fingerprints_match": fingerprints_match,
    "baseline_successes": baseline_successes,
    "candidate_successes": candidate_successes,
    "gained_seeds": gained,
    "lost_seeds": lost,
    "cursor_stall_recovery_observed_seeds": recovery_seeds,
    "causal_gained_seeds": causal_gained,
    "candidate_error_seeds": errors,
    "accepted_for_full_regression": accepted,
}
(CANDIDATE / "paired_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, indent=2))
