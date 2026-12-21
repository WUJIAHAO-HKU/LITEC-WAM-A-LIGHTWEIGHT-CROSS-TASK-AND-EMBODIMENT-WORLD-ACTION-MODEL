#!/usr/bin/env python3
"""Assemble Phase1201: the deployable unified Phase1196 score champion.

No individual rollout is selected.  Every task is sourced in full from one
predeclared artifact, and all eight fixed closed-loop seeds must pass the
protocol, fingerprint, adapter, and privilege-isolation checks.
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
PUT_GATE = "phase918_rlbench_put_endpoint_rank0_paired8"
PICK_GATE = "phase1082_rlbench_pick_factorized_endpoint_gate8"
FRIDGE_GATE = "phase1084_rlbench_open_fridge_fixed_pick_composite_gate"
MICROWAVE_GATE = "phase1060_rlbench_open_microwave_sparse_rank2_gate8"
SLIDE_GATE = "phase1048_rlbench_slide_confirmed_release_gate"
UNPLUG_GATE = "phase1064_rlbench_unplug_sparse_rank1_gate8"
COMPOSED_CONTACT_GATE = "phase1200b_rlbench_composed_contact_routes_gate24"
TOILET_DOWN_GATE = COMPOSED_CONTACT_GATE
TAKE_UMBRELLA_GATE = COMPOSED_CONTACT_GATE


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
    if task == "take_umbrella_out_of_umbrella_stand":
        return TAKE_UMBRELLA_GATE
    if task == "toilet_seat_down":
        return TOILET_DOWN_GATE
    if task == "put_umbrella_in_umbrella_stand":
        return PUT_GATE
    if task == "pick_and_lift":
        return PICK_GATE
    if task == "open_fridge":
        return FRIDGE_GATE
    if task == "open_microwave":
        return MICROWAVE_GATE
    if task == "slide_cabinet_open":
        return SLIDE_GATE
    if task == "unplug_charger":
        return UNPLUG_GATE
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
        default=Path("results/phase1201_rlbench_unified_champion"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results"
    summaries = {
        name: load_summary(results, name)
        for name in (
            PARENT, PUT_GATE, PICK_GATE, FRIDGE_GATE, MICROWAVE_GATE,
            SLIDE_GATE, UNPLUG_GATE, TOILET_DOWN_GATE, TAKE_UMBRELLA_GATE,
        )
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

    put_task = "put_umbrella_in_umbrella_stand"
    parent_put = {
        seed for seed in SEEDS
        if load_rollout(results, PARENT, put_task, seed)["success"]
    }
    candidate_put = {
        seed for seed in SEEDS
        if load_rollout(results, PUT_GATE, put_task, seed)["success"]
    }
    lost_put = sorted(parent_put - candidate_put)
    gained_put = sorted(candidate_put - parent_put)
    if lost_put:
        raise RuntimeError(f"Put gate loses parent successes: {lost_put}")
    if len(candidate_put) < 3 or not gained_put:
        raise RuntimeError(
            f"Put gate does not provide the required strict gain: {sorted(candidate_put)}"
        )

    successes = sum(value["successes"] for value in per_task.values())
    trials = sum(value["trials"] for value in per_task.values())
    if per_task["pick_and_lift"]["successes"] != 8:
        raise RuntimeError("Pick gate is not 8/8")
    if per_task["open_fridge"]["successes"] < 5:
        raise RuntimeError("fixed-state OpenFridge gate is below 5/8")
    parent_microwave = {
        seed for seed in SEEDS
        if load_rollout(results, PARENT, "open_microwave", seed)["success"]
    }
    candidate_microwave = {
        seed for seed in SEEDS
        if load_rollout(results, MICROWAVE_GATE, "open_microwave", seed)["success"]
    }
    lost_microwave = sorted(parent_microwave - candidate_microwave)
    gained_microwave = sorted(candidate_microwave - parent_microwave)
    if lost_microwave or len(candidate_microwave) != 8 or not gained_microwave:
        raise RuntimeError(
            "OpenMicrowave gate is not a strict no-regression 8/8 improvement: "
            f"gained={gained_microwave} lost={lost_microwave}"
        )
    task_gate_sets = {}
    for task, gate in (
        ("slide_cabinet_open", SLIDE_GATE),
        ("unplug_charger", UNPLUG_GATE),
        ("toilet_seat_down", TOILET_DOWN_GATE),
        ("take_umbrella_out_of_umbrella_stand", TAKE_UMBRELLA_GATE),
    ):
        parent_set = {
            seed for seed in SEEDS if load_rollout(results, PARENT, task, seed)["success"]
        }
        candidate_set = {
            seed for seed in SEEDS if load_rollout(results, gate, task, seed)["success"]
        }
        lost = sorted(parent_set - candidate_set)
        gained = sorted(candidate_set - parent_set)
        if lost or len(candidate_set) != 8 or not gained:
            raise RuntimeError(
                f"{task} gate is not a strict no-regression 8/8 improvement: "
                f"gained={gained} lost={lost}"
            )
        task_gate_sets[task] = (parent_set, candidate_set, gained, lost)
    if successes != 104 or trials != 120:
        raise RuntimeError(f"unified candidate does not preserve 104/120: {successes}/{trials}")

    output = {
        "schema": "sparseroute-wam.rlbench-phase1201-unified-champion.v1",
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
            "parent_champion_successes": 104,
            "strictly_improved": False,
            "score_preserved_from_phase1196": True,
            "single_service_contact_composition_gate": "23/24 with 0 errors",
            "put_parent_success_seeds": sorted(parent_put),
            "put_candidate_success_seeds": sorted(candidate_put),
            "put_gained_success_seeds": gained_put,
            "put_lost_success_seeds": lost_put,
            "put_gate": "3/8 with no lost parent success",
            "pick_gate": "8/8",
            "open_fridge_gate_minimum": "5/8",
            "open_microwave_parent_success_seeds": sorted(parent_microwave),
            "open_microwave_candidate_success_seeds": sorted(candidate_microwave),
            "open_microwave_gained_success_seeds": gained_microwave,
            "open_microwave_lost_success_seeds": lost_microwave,
            "open_microwave_gate": "8/8 with no lost parent success",
            "slide_gate": "8/8 with no lost parent success",
            "slide_gained_success_seeds": task_gate_sets["slide_cabinet_open"][2],
            "slide_lost_success_seeds": task_gate_sets["slide_cabinet_open"][3],
            "unplug_gate": "8/8 with no lost parent success",
            "unplug_gained_success_seeds": task_gate_sets["unplug_charger"][2],
            "unplug_lost_success_seeds": task_gate_sets["unplug_charger"][3],
            "toilet_seat_down_gate": "8/8 with no lost parent success",
            "toilet_seat_down_gained_success_seeds": task_gate_sets["toilet_seat_down"][2],
            "toilet_seat_down_lost_success_seeds": task_gate_sets["toilet_seat_down"][3],
            "take_umbrella_gate": "8/8 with no lost parent success",
            "take_umbrella_gained_success_seeds": task_gate_sets["take_umbrella_out_of_umbrella_stand"][2],
            "take_umbrella_lost_success_seeds": task_gate_sets["take_umbrella_out_of_umbrella_stand"][3],
        },
    }
    out = args.out if args.out.is_absolute() else root / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"successes": successes, "trials": trials, "out": str(out)}))


if __name__ == "__main__":
    main()
