#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results/phase822_rlbench_put_selection_baseline/summary.json"
CANDIDATE = ROOT / "results/phase823_rlbench_put_selection_geometry_knn/summary.json"
OUT = ROOT / "results/phase824_rlbench_put_geometry_knn_selection/decision.json"
TASK = "put_umbrella_in_umbrella_stand"
SEEDS = tuple(range(730064, 730072))


def load(path: Path) -> dict:
    payload = json.loads(path.read_text())
    assert payload["protocol"]["optimization_episode_indices"] == [0, 63]
    assert payload["protocol"]["official_validation_used"] is False
    assert payload["protocol"]["sealed_test_used"] is False
    assert payload["rollout_seeds"] == list(range(730064, 730072))
    assert payload["trials"] == 8
    return payload


def load_rollouts(root: Path) -> dict[int, dict]:
    rows = {}
    for path in root.glob("closed_loop_gate/**/*.json"):
        payload = json.loads(path.read_text())
        for rollout in payload.get("rollouts", []):
            if rollout.get("task") != TASK:
                raise RuntimeError(f"unexpected task in {path}: {rollout.get('task')}")
            seed = int(rollout["seed"])
            if seed in rows:
                raise RuntimeError(f"duplicate rollout seed {seed} in {root}")
            rows[seed] = rollout
    if set(rows) != set(SEEDS):
        raise RuntimeError(f"paired rollout seed contract violation in {root}")
    return rows


def fingerprint(rollout: dict):
    return rollout.get("actual_initial_observation_fingerprint") or rollout.get(
        "initial_observation_fingerprint"
    )


baseline = load(BASELINE)
candidate = load(CANDIDATE)
baseline_rollouts = load_rollouts(BASELINE.parent)
candidate_rollouts = load_rollouts(CANDIDATE.parent)
fingerprint_mismatches = [
    seed
    for seed in SEEDS
    if fingerprint(baseline_rollouts[seed]) != fingerprint(candidate_rollouts[seed])
]
baseline_success = int(baseline["successes"])
candidate_success = int(candidate["successes"])
accepted = candidate_success > baseline_success and not fingerprint_mismatches
decision = {
    "schema": "sparseroute-wam.rlbench-phase824-put-geometry-knn-selection.v1",
    "selection_episode_indices": [64, 71],
    "official_validation_used": False,
    "sealed_test_used": False,
    "baseline_successes": baseline_success,
    "candidate_successes": candidate_success,
    "trials": 8,
    "fingerprint_mismatches": fingerprint_mismatches,
    "accepted": accepted,
    "rule": (
        "candidate successes must strictly exceed paired baseline successes "
        "with identical per-seed initial RGB-D fingerprints"
    ),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
print(json.dumps(decision, indent=2, sort_keys=True))
raise SystemExit(0 if accepted else 1)
