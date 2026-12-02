#!/usr/bin/env python3
"""Compare Phase101 LIBERO closed-loop retention against Phase52 state by state."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TASKS = {
    "spatial0": ("libero_spatial", 0, 50),
    "spatial3": ("libero_spatial", 3, 10),
    "object1": ("libero_object", 1, 10),
    "object9": ("libero_object", 9, 10),
    "libero10_task5": ("libero_10", 5, 10),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_task(path: Path, suite: str, task_id: int, trials: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    run = payload["run"]
    expected_indices = list(range(trials))
    contract = {
        "num_trials_requested": trials,
        "initial_state_indices": expected_indices,
        "video_limit": 0,
        "nesy": False,
        "use_wrist": True,
        "policy_seed": 0,
        "success_rates_comparable": True,
        "trace_enabled": False,
    }
    observed = {
        "num_trials_requested": run["num_trials_requested"],
        "initial_state_indices": run["initial_state_indices"],
        "video_limit": run["video_limit"],
        "nesy": run["nesy"],
        "use_wrist": run["use_wrist"],
        "policy_seed": run["policy_seed"],
        "success_rates_comparable": run["success_rates_comparable"],
        "trace_enabled": run["trace"]["enabled"],
    }
    if observed != contract:
        raise RuntimeError(f"protocol mismatch in {path}: {observed} != {contract}")
    rows = payload[suite]["tasks"]
    if len(rows) != 1 or int(rows[0]["task_id"]) != task_id:
        raise RuntimeError(f"unexpected task payload in {path}")
    rollouts = rows[0]["rollouts"]
    if len(rollouts) != trials:
        raise RuntimeError(f"rollout count mismatch in {path}")
    by_state = {}
    for rollout in rollouts:
        state = int(rollout["initial_state_index"])
        if state in by_state:
            raise RuntimeError(f"duplicate initial state {state} in {path}")
        if int(rollout["max_steps"]) != 300:
            raise RuntimeError(f"max-step mismatch in {path}")
        if rollout["policy"] != {"nesy": False, "use_wrist": True}:
            raise RuntimeError(f"policy contract mismatch in {path}")
        by_state[state] = {
            "success": bool(rollout["success"]),
            "steps": int(rollout["steps"]),
            "environment_seed": int(rollout["rng_contract"]["environment_seed"]),
        }
    if sorted(by_state) != expected_indices:
        raise RuntimeError(f"initial-state coverage mismatch in {path}")
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "successes": sum(row["success"] for row in by_state.values()),
        "trials": trials,
        "by_state": by_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument(
        "--adapter-kind", choices=("baseline", "rlbench", "arx5"), required=True
    )
    parser.add_argument("--enforce-nondegradation", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    references = {
        "spatial0": args.reference_root / "full50" / "all_s300_lr5e4.json",
        **{
            name: args.reference_root / "champion_other4_full10" / f"{name}.json"
            for name in TASKS
            if name != "spatial0"
        },
    }
    task_results = {}
    for name, (suite, task_id, trials) in TASKS.items():
        reference = load_task(references[name], suite, task_id, trials)
        candidate = load_task(args.candidate_root / f"{name}.json", suite, task_id, trials)
        comparisons = {}
        for state in range(trials):
            left = reference["by_state"][state]
            right = candidate["by_state"][state]
            if left["environment_seed"] != right["environment_seed"]:
                raise RuntimeError(f"environment seed mismatch for {name} state {state}")
            comparisons[str(state)] = {
                "reference_success": left["success"],
                "candidate_success": right["success"],
                "success_equal": left["success"] == right["success"],
                "reference_steps": left["steps"],
                "candidate_steps": right["steps"],
            }
        task_results[name] = {
            "reference": {k: v for k, v in reference.items() if k != "by_state"},
            "candidate": {k: v for k, v in candidate.items() if k != "by_state"},
            "success_delta": candidate["successes"] - reference["successes"],
            "success_vector_exact": all(
                row["success_equal"] for row in comparisons.values()
            ),
            "per_state": comparisons,
        }

    reference_representative = sum(
        task_results[name]["reference"]["successes"]
        if name != "spatial0"
        else sum(
            task_results[name]["per_state"][str(state)]["reference_success"]
            for state in range(10)
        )
        for name in TASKS
    )
    candidate_representative = sum(
        task_results[name]["candidate"]["successes"]
        if name != "spatial0"
        else sum(
            task_results[name]["per_state"][str(state)]["candidate_success"]
            for state in range(10)
        )
        for name in TASKS
    )
    payload = {
        "schema": "sparseroute-wam.phase101-libero-closed-loop-retention.v1",
        "adapter_kind": args.adapter_kind,
        "contract": {
            "image_size": 64,
            "use_wrist": True,
            "max_steps": 300,
            "video_limit": 0,
            "trace": False,
            "policy_seed": 0,
            "initial_states": "fixed and paired",
        },
        "task_results": task_results,
        "spatial0_pressure": {
            "reference": task_results["spatial0"]["reference"]["successes"],
            "candidate": task_results["spatial0"]["candidate"]["successes"],
            "trials": 50,
        },
        "five_task_representative": {
            "reference": reference_representative,
            "candidate": candidate_representative,
            "trials": 50,
        },
        "all_task_success_vectors_exact": all(
            row["success_vector_exact"] for row in task_results.values()
        ),
        "empirical_non_degradation": (
            task_results["spatial0"]["candidate"]["successes"]
            >= task_results["spatial0"]["reference"]["successes"]
            and candidate_representative >= reference_representative
        ),
        "nondegradation_gate_enforced": args.enforce_nondegradation,
        "interpretation": (
            "Historical Phase52 results are a reference, not a paired contemporary "
            "control. A miss does not diagnose forgetting because the original "
            "non-deterministic service can vary on replay."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2) + "\n"
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf-8")
    temporary.replace(args.output)
    if args.enforce_nondegradation and not payload["empirical_non_degradation"]:
        raise RuntimeError("Phase101 empirical LIBERO non-degradation gate failed")


if __name__ == "__main__":
    main()
