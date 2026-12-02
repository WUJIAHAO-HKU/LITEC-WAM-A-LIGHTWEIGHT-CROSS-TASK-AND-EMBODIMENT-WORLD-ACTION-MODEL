#!/usr/bin/env python3
"""Strict paired selection for frozen-object Plug SE(3) push."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TASK = "plug_charger_in_power_supply"
SEEDS = tuple(range(730064, 730072))
SOURCES = {
    "baseline": ROOT / "results/phase819_rlbench_plug_selection_baseline",
    "margin2mm": ROOT / "results/phase820_rlbench_plug_selection_trainonly_margin2mm",
    "yaw_margin2mm": ROOT / "results/phase827_rlbench_plug_selection_yaw_margin2mm",
    "contact_search": ROOT / "results/phase833_rlbench_plug_selection_contact_search",
    "robust_endpoint": ROOT / "results/phase835_rlbench_plug_selection_robust_endpoint",
    "robust_contact": ROOT / "results/phase837_rlbench_plug_selection_robust_contact",
    "visual_servo": ROOT / "results/phase841_rlbench_plug_selection_visual_servo",
    "fixed_visual_release": ROOT / "results/phase843_rlbench_plug_selection_fixed_visual_release",
    "online_pose_servo": ROOT / "results/phase847_rlbench_plug_selection_pose_servo",
    "frozen_pose_servo": ROOT / "results/phase849_rlbench_plug_selection_frozen_pose_servo",
    "frozen_object_pose": ROOT / "results/phase851_rlbench_plug_selection_frozen_object_pose",
    "se3_push": ROOT / "results/phase853_rlbench_plug_selection_se3_push",
}
OUT = ROOT / "results/phase854_rlbench_plug_se3_push_selection/decision.json"


def load_summary(root: Path) -> dict:
    payload = json.loads((root / "summary.json").read_text())
    assert payload["protocol"]["optimization_episode_indices"] == [0, 63]
    assert payload["protocol"]["offline_selection_episode_indices"] == [64, 71]
    assert payload["protocol"]["official_validation_used"] is False
    assert payload["protocol"]["sealed_test_used"] is False
    assert payload["rollout_seeds"] == list(SEEDS)
    assert payload["trials"] == len(SEEDS)
    return payload


def load_rollouts(root: Path) -> dict[int, dict]:
    rows = {}
    for path in root.glob("closed_loop_gate/**/*.json"):
        payload = json.loads(path.read_text())
        for rollout in payload.get("rollouts", []):
            if rollout.get("task") != TASK:
                raise RuntimeError(f"unexpected task in {path}")
            seed = int(rollout["seed"])
            if seed in rows:
                raise RuntimeError(f"duplicate seed {seed} in {root}")
            rows[seed] = rollout
    if set(rows) != set(SEEDS):
        raise RuntimeError(f"paired rollout contract violation in {root}")
    return rows


def fingerprint(rollout: dict):
    return rollout.get("actual_initial_observation_fingerprint") or rollout.get(
        "initial_observation_fingerprint"
    )


summaries = {name: load_summary(root) for name, root in SOURCES.items()}
rollouts = {name: load_rollouts(root) for name, root in SOURCES.items()}
candidate_name = "se3_push"
simpler_names = tuple(name for name in SOURCES if name != candidate_name)
champion_name = max(simpler_names, key=lambda name: summaries[name]["successes"])
champion = rollouts[champion_name]
candidate = rollouts[candidate_name]
fingerprint_mismatches = [
    seed for seed in SEEDS if fingerprint(champion[seed]) != fingerprint(candidate[seed])
]
champion_success_seeds = [seed for seed in SEEDS if champion[seed].get("success")]
candidate_success_seeds = [seed for seed in SEEDS if candidate[seed].get("success")]
lost_success_seeds = sorted(set(champion_success_seeds) - set(candidate_success_seeds))
new_success_seeds = sorted(set(candidate_success_seeds) - set(champion_success_seeds))
champion_errors = sum(row.get("error") is not None for row in champion.values())
candidate_errors = sum(row.get("error") is not None for row in candidate.values())
accepted = (
    len(candidate_success_seeds) > len(champion_success_seeds)
    and not lost_success_seeds
    and not fingerprint_mismatches
    and candidate_errors <= champion_errors
)
decision = {
    "schema": "sparseroute-wam.rlbench-phase854-plug-se3-push-selection.v1",
    "selection_episode_indices": [64, 71],
    "official_validation_used": False,
    "sealed_test_used": False,
    "champion_variant": champion_name,
    "champion_successes": len(champion_success_seeds),
    "champion_success_seeds": champion_success_seeds,
    "candidate_variant": candidate_name,
    "candidate_successes": len(candidate_success_seeds),
    "candidate_success_seeds": candidate_success_seeds,
    "new_success_seeds": new_success_seeds,
    "lost_success_seeds": lost_success_seeds,
    "fingerprint_mismatches": fingerprint_mismatches,
    "champion_errors": champion_errors,
    "candidate_errors": candidate_errors,
    "accepted": accepted,
    "rule": (
        "candidate must strictly beat the best paired simpler policy, preserve "
        "all champion successes, match RGB-D fingerprints, and add no errors"
    ),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
temporary = OUT.with_suffix(OUT.suffix + ".tmp")
temporary.write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
os.replace(temporary, OUT)
print(json.dumps(decision, indent=2, sort_keys=True))
raise SystemExit(0 if accepted else 1)
