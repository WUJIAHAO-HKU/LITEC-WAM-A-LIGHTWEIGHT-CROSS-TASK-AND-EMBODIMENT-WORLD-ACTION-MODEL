#!/usr/bin/env python3
"""Strictly merge terminal fixed-seed RLBench task shards."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--expected-tasks", nargs="+", required=True)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    documents = [json.loads(path.read_text()) for path in args.sources]
    first = documents[0]
    scalar_contract = (
        "benchmark", "action_mode", "action_dim", "protocol",
        "protocol_manifest", "split", "max_steps",
    )
    for document in documents:
        for key in scalar_contract:
            if document.get(key) != first.get(key):
                raise RuntimeError(f"shard contract mismatch for {key}: {document.get(key)!r}")
        if document.get("split") != "validation":
            raise RuntimeError("only fixed validation shards may be merged")
        if document.get("evaluation_complete") is False:
            raise RuntimeError("incomplete journal source may not be merged")

    rollouts = [item for document in documents for item in document.get("rollouts", [])]
    identities = [
        (str(item["task"]), int(item["variation"]), int(item["seed"]))
        for item in rollouts
    ]
    if len(set(identities)) != len(identities):
        raise RuntimeError(f"duplicate rollout identities: {identities}")
    if any(seed != args.expected_seed for _, _, seed in identities):
        raise RuntimeError(f"unexpected seed in {identities}")

    actual_tasks = sorted(task for task, _, _ in identities)
    expected_tasks = sorted(args.expected_tasks)
    if actual_tasks != expected_tasks:
        raise RuntimeError(
            f"task coverage mismatch: actual={actual_tasks} expected={expected_tasks}"
        )

    task_variations: dict[str, list[int]] = {}
    for document in documents:
        for task, variations in document.get("task_variations", {}).items():
            normalized = sorted(int(value) for value in variations)
            if task in task_variations and task_variations[task] != normalized:
                raise RuntimeError(f"variation mismatch for {task}")
            task_variations[task] = normalized
    for task, variation, _ in identities:
        if variation not in task_variations.get(task, []):
            raise RuntimeError(f"rollout variation missing from contract: {task} v{variation}")

    rollouts.sort(key=lambda item: str(item["task"]))
    task_rates = {str(item["task"]): float(bool(item["success"])) for item in rollouts}
    payload = {key: first.get(key) for key in scalar_contract}
    payload.update({
        "task_variations": dict(sorted(task_variations.items())),
        "seed_base": args.expected_seed,
        "episodes_per_task": 1,
        "completed_rollouts": len(rollouts),
        "expected_rollouts": len(expected_tasks),
        "evaluation_complete": True,
        "overall_mean_success_rate": sum(bool(item["success"]) for item in rollouts) / len(rollouts),
        "per_task_success_rate": task_rates,
        "rollouts": rollouts,
        "source_provenance": [
            {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "environment_step_timeout_seconds": document.get(
                    "environment_step_timeout_seconds"
                ),
                "rollout_count": len(document.get("rollouts", [])),
            }
            for path, document in zip(args.sources, documents)
        ],
        "phase104_missing_tasks_independent_simulator_per_task": True,
        "legacy_completed_sources_reused": True,
        "timeout_semantics_for_phase104_sources": "episode error/failure; no retry",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "sha256": sha256(args.output),
        "tasks": actual_tasks,
        "successes": sum(bool(item["success"]) for item in rollouts),
        "trials": len(rollouts),
        "errors": sum(item.get("error") is not None for item in rollouts),
    }, indent=2))


if __name__ == "__main__":
    main()
