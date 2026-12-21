#!/usr/bin/env python3
"""Merge the same-policy Phase1065 prefix and Phase1065b resume results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


TASKS = (
    "reach_target",
    "close_box",
    "close_microwave",
    "plug_charger_in_power_supply",
    "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand",
    "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open",
    "close_fridge",
    "pick_and_lift",
    "open_box",
    "open_microwave",
    "unplug_charger",
    "toilet_seat_up",
    "open_fridge",
)
PREFIX_TASKS = frozenset(TASKS[:3])
SEEDS = tuple(range(730072, 730080))


def result_path(root: Path, task: str, seed: int) -> Path:
    return root / "closed_loop_gate" / f"{task}_seed{seed}" / f"{task}.json"


def load_single_rollout(path: Path) -> dict:
    payload = json.loads(path.read_text())
    rows = payload.get("rollouts")
    if not isinstance(rows, list) or len(rows) != 1 or "success" not in rows[0]:
        raise ValueError(f"incomplete rollout result: {path}")
    return rows[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    resume_summary = json.loads((args.resume / "summary.json").read_text())
    if resume_summary.get("trials") != 96:
        raise ValueError("resume summary must contain exactly 96 trials")
    if set(resume_summary.get("per_task", {})) != set(TASKS[3:]):
        raise ValueError("resume summary task set is not the expected final 12 tasks")

    per_task: dict[str, dict] = {}
    source_by_task: dict[str, str] = {}
    for task in TASKS:
        source = args.prefix if task in PREFIX_TASKS else args.resume
        source_by_task[task] = str(source.resolve())
        rows = [load_single_rollout(result_path(source, task, seed)) for seed in SEEDS]
        successes = sum(bool(row["success"]) for row in rows)
        error_types: dict[str, int] = {}
        for row in rows:
            if row.get("error") is not None:
                name = str(row["error"])
                error_types[name] = error_types.get(name, 0) + 1
        per_task[task] = {
            "successes": successes,
            "trials": len(rows),
            "success_rate": successes / len(rows),
            "errors": sum(error_types.values()),
            "error_types": error_types,
        }

    successes = sum(row["successes"] for row in per_task.values())
    trials = sum(row["trials"] for row in per_task.values())
    if trials != 120 or any(row["trials"] != 8 for row in per_task.values()):
        raise AssertionError("merged result must be exactly 15 tasks x 8 seeds")

    policy = dict(resume_summary["policy"])
    policy["phase1065c_interrupted_resume_merge"] = {
        "same_policy_configuration": True,
        "completed_prefix_tasks": list(TASKS[:3]),
        "resumed_tasks": list(TASKS[3:]),
        "resume_reason": "worker startup CUDA OOM caused by external GPU contention",
        "result_source_by_task": source_by_task,
        "no_trial_resampled": True,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    }
    summary = {
        "schema": "sparseroute-wam.rlbench-phase1065c-strict-composite-v33-merged.v1",
        "protocol": resume_summary["protocol"],
        "policy": policy,
        "rollout_seeds": list(SEEDS),
        "successes": successes,
        "trials": trials,
        "errors": sum(row["errors"] for row in per_task.values()),
        "macro_success_rate": sum(row["success_rate"] for row in per_task.values()) / len(per_task),
        "micro_success_rate": successes / trials,
        "per_task": per_task,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    temporary = args.out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, args.out / "summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
