#!/usr/bin/env python3
"""Assemble a strict MT15 result from predeclared whole-task evaluation gates.

This script never selects individual seeds.  Each task is sourced in full from
one fixed evaluation artifact, verifies all eight closed-loop rollouts and
their initial-state fingerprints, and refuses to emit a result unless it
strictly exceeds the 97/120 Phase913 champion.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
SEEDS = tuple(range(730072, 730080))
PARENT = "phase913_rlbench_strict_composite_v28_put_sparse_body"
PICK_GATE = "phase1082_rlbench_pick_factorized_endpoint_gate8"
FRIDGE_GATE = "phase1084_rlbench_open_fridge_fixed_pick_composite_gate"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_summary(results: Path, name: str) -> dict:
    path = results / name / "summary.json"
    if not path.exists():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text())
    protocol = value.get("protocol", {})
    if protocol.get("official_validation_used") is not False:
        raise RuntimeError(f"{name} used or did not declare official validation isolation")
    if protocol.get("sealed_test_used") is not False:
        raise RuntimeError(f"{name} used or did not declare sealed-test isolation")
    policy = value.get("policy", {})
    if policy.get("shared_adapter_frozen") is not True:
        raise RuntimeError(f"{name} did not prove its shared adapter was frozen")
    if policy.get("simulator_privileged_state_used") is not False:
        raise RuntimeError(f"{name} used or did not reject simulator privileged state")
    if policy.get("official_validation_data_used") is not False:
        raise RuntimeError(f"{name} used or did not reject official validation data")
    if policy.get("sealed_test_data_used") is not False:
        raise RuntimeError(f"{name} used or did not reject sealed test data")
    return value


def source_for_task(task: str) -> str:
    if task == "pick_and_lift":
        return PICK_GATE
    if task == "open_fridge":
        return FRIDGE_GATE
    return PARENT


def load_rollout(results: Path, source: str, task: str, seed: int) -> dict:
    path = (
        results
        / source
        / "closed_loop_gate"
        / f"{task}_seed{seed}"
        / f"{task}.json"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text())
    if payload.get("evaluation_complete") is not True:
        raise RuntimeError(f"incomplete evaluation: {path}")
    rows = payload.get("rollouts", [])
    if len(rows) != 1:
        raise RuntimeError(f"expected exactly one rollout: {path}")
    row = rows[0]
    if row.get("task") != task or int(row.get("seed", -1)) != seed:
        raise RuntimeError(f"task/seed mismatch: {path}")
    expected = row.get("initial_observation_fingerprint")
    actual = row.get("actual_initial_observation_fingerprint")
    if not expected or expected != actual:
        raise RuntimeError(f"initial-state fingerprint mismatch: {path}")
    if row.get("validation_task_state") is not None:
        raise RuntimeError(f"privileged validation state present: {path}")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/phase1085_rlbench_task_isolated_champion"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results"
    summaries = {
        name: load_summary(results, name)
        for name in (PARENT, PICK_GATE, FRIDGE_GATE)
    }
    adapter_hashes = {
        summary.get("policy", {}).get("adapter_sha256")
        for summary in summaries.values()
    }
    if len(adapter_hashes) != 1 or None in adapter_hashes:
        raise RuntimeError(f"component adapter hashes differ: {adapter_hashes}")

    per_task: dict[str, dict] = {}
    provenance: dict[str, str] = {}
    for task in TASKS:
        source = source_for_task(task)
        provenance[task] = source
        rows = [load_rollout(results, source, task, seed) for seed in SEEDS]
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
            "whole_task_source": source,
        }

    successes = sum(value["successes"] for value in per_task.values())
    trials = sum(value["trials"] for value in per_task.values())
    if per_task["pick_and_lift"]["successes"] != 8:
        raise RuntimeError("Pick gate is not 8/8")
    if per_task["open_fridge"]["successes"] < 5:
        raise RuntimeError("fixed-state OpenFridge gate is below 5/8")
    if successes <= 97 or trials != 120:
        raise RuntimeError(f"candidate does not beat 97/120: {successes}/{trials}")

    output = {
        "schema": "sparseroute-wam.rlbench-phase1085-task-isolated-champion.v1",
        "protocol": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "closed_loop_gate_episode_indices": [72, 79],
            "official_validation_episode_indices": [80, 89],
            "official_validation_used": False,
            "sealed_test_used": False,
            "aggregation_unit": "predeclared whole task; never individual seed",
        },
        "policy": {
            "adapter_sha256": next(iter(adapter_hashes)),
            "shared_body_frozen": True,
            "simulator_privileged_state_used": False,
            "whole_task_provenance": provenance,
            "component_summaries_sha256": {
                name: sha256(results / name / "summary.json") for name in summaries
            },
        },
        "rollout_seeds": list(SEEDS),
        "successes": successes,
        "trials": trials,
        "errors": sum(value["errors"] for value in per_task.values()),
        "micro_success_rate": successes / trials,
        "macro_success_rate": sum(
            value["success_rate"] for value in per_task.values()
        ) / len(per_task),
        "per_task": per_task,
        "acceptance": {
            "parent_champion_successes": 97,
            "strictly_improved": True,
            "pick_gate": "8/8",
            "open_fridge_gate_minimum": "5/8",
        },
    }
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"successes": successes, "trials": trials, "out": str(out)}))


if __name__ == "__main__":
    main()
