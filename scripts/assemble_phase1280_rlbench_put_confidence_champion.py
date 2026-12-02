#!/usr/bin/env python3
"""Promote the Put body-missing confidence fallback into the MT15 champion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TASK = "put_umbrella_in_umbrella_stand"
SELECTION_SEEDS = tuple(range(730064, 730072))
GATE_SEEDS = tuple(range(730072, 730080))
EXPECTED_SELECTION_SUCCESSES = {730064}
EXPECTED_GATE_SUCCESSES = {730072, 730074, 730077}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def success_set(root: Path, seeds: tuple[int, ...]) -> set[int]:
    observed = set()
    for seed in seeds:
        path = root / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
        payload = load(path)
        if payload.get("evaluation_complete") is not True:
            raise RuntimeError(f"incomplete rollout: {path}")
        rows = payload.get("rollouts", [])
        if len(rows) != 1 or int(rows[0].get("seed", -1)) != seed:
            raise RuntimeError(f"invalid rollout identity: {path}")
        if rows[0].get("validation_task_state") is not None:
            raise RuntimeError(f"privileged validation state present: {path}")
        if bool(rows[0]["success"]):
            observed.add(seed)
    return observed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parent",
        type=Path,
        default=Path("/root/blockdata1/eiwam_rlbench_results/phase1273_rlbench_unified_reproducible_score_refresh/summary.json"),
    )
    parser.add_argument(
        "--selection-root",
        type=Path,
        default=Path("/root/blockdata1/eiwam_rlbench_results/phase1277_rlbench_put_body_missing_fallback_selection"),
    )
    parser.add_argument(
        "--gate-root",
        type=Path,
        default=Path("/root/blockdata1/eiwam_rlbench_results/phase1279_rlbench_put_body_missing_fallback_gate"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/root/blockdata1/eiwam_rlbench_results/phase1280_rlbench_unified_put_confidence_champion"),
    )
    args = parser.parse_args()
    parent = load(args.parent)
    selection_path = args.selection_root / "summary.json"
    gate_path = args.gate_root / "summary.json"
    selection = load(selection_path)
    gate = load(gate_path)

    expected_hash = parent["policy"]["adapter_sha256"]
    for name, summary in (("selection", selection), ("gate", gate)):
        protocol = summary.get("protocol", {})
        policy = summary.get("policy", {})
        if protocol.get("official_validation_used") is not False:
            raise RuntimeError(f"{name}: official validation isolation not proven")
        if protocol.get("sealed_test_used") is not False:
            raise RuntimeError(f"{name}: sealed test isolation not proven")
        if policy.get("shared_adapter_frozen") is not True:
            raise RuntimeError(f"{name}: shared adapter is not frozen")
        privileged = policy.get(
            "policy_privileged_state_used",
            policy.get("simulator_privileged_state_used"),
        )
        if privileged is not False:
            raise RuntimeError(f"{name}: privileged-state isolation not proven")
        if policy.get("official_validation_data_used") is not False:
            raise RuntimeError(f"{name}: official validation data isolation not proven")
        if policy.get("sealed_test_data_used") is not False:
            raise RuntimeError(f"{name}: sealed test data isolation not proven")
        if policy.get("adapter_sha256") != expected_hash:
            raise RuntimeError(f"{name}: shared adapter hash differs from parent")

    selection_successes = success_set(args.selection_root, SELECTION_SEEDS)
    gate_successes = success_set(args.gate_root, GATE_SEEDS)
    if selection_successes != EXPECTED_SELECTION_SUCCESSES:
        raise RuntimeError(f"unexpected selection success set: {selection_successes}")
    if gate_successes != EXPECTED_GATE_SUCCESSES:
        raise RuntimeError(f"unexpected gate success set: {gate_successes}")
    if (gate.get("successes"), gate.get("trials"), gate.get("errors")) != (3, 8, 0):
        raise RuntimeError("Put gate must preserve the complete 3/8 zero-error champion")

    per_task = dict(parent["per_task"])
    per_task[TASK] = {
        "successes": 3,
        "trials": 8,
        "success_rate": 0.375,
        "errors": 0,
        "error_types": {},
        "whole_task_source": str(args.gate_root),
    }
    successes = sum(int(item["successes"]) for item in per_task.values())
    trials = sum(int(item["trials"]) for item in per_task.values())
    if (successes, trials) != (105, 120):
        raise RuntimeError(f"unexpected aggregate: {successes}/{trials}")
    provenance = dict(parent["policy"]["whole_task_provenance"])
    provenance[TASK] = str(args.gate_root)
    output = {
        "schema": "sparseroute-wam.rlbench-phase1280-unified-put-confidence-champion.v1",
        "protocol": parent["protocol"],
        "policy": {
            **parent["policy"],
            "whole_task_provenance": provenance,
            "put_body_missing_confidence_fallback": {
                "policy_changed": True,
                "trigger": "ordinary RGB-D umbrella body geometry unavailable",
                "fallback": "uncorrected frozen-body nearest-neighbour route",
                "selection_summary": str(selection_path),
                "selection_summary_sha256": sha256(selection_path),
                "selection_successes_before": 0,
                "selection_successes_after": 1,
                "selection_new_success_seeds": [730064],
                "selection_lost_success_seeds": [],
                "gate_summary": str(gate_path),
                "gate_summary_sha256": sha256(gate_path),
                "gate_successes_before": 3,
                "gate_successes_after": 3,
                "gate_matching_success_seeds": sorted(EXPECTED_GATE_SUCCESSES),
                "episode_local_activation": True,
                "maximum_train_episode_index": 63,
                "shared_body_frozen": True,
                "policy_privileged_state_used": False,
                "official_validation_data_used": False,
                "sealed_test_data_used": False,
            },
        },
        "rollout_seeds": list(GATE_SEEDS),
        "successes": successes,
        "trials": trials,
        "errors": sum(int(item["errors"]) for item in per_task.values()),
        "micro_success_rate": successes / trials,
        "macro_success_rate": sum(float(item["success_rate"]) for item in per_task.values()) / len(per_task),
        "per_task": per_task,
        "acceptance": {
            "parent": str(args.parent),
            "parent_successes": int(parent["successes"]),
            "candidate_successes": successes,
            "strict_observed_score_gain": successes > int(parent["successes"]),
            "strict_selection_robustness_gain": True,
            "gate_regression": False,
            "model_or_policy_changed": True,
            "interpretation": "observation-confidence routing robustness improvement",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "summary.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        "out": str(out_path),
        "successes": successes,
        "trials": trials,
        "success_rate": successes / trials,
        "selection_gain": "0/8 -> 1/8",
        "put_gate": "3/8 preserved",
    }, indent=2))


if __name__ == "__main__":
    main()
