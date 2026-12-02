#!/usr/bin/env python3
"""Strictly merge independent fixed-seed RLBench evaluator artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()

    documents = [json.loads(path.read_text()) for path in args.sources]
    first = documents[0]
    contract_keys = (
        "benchmark", "action_mode", "action_dim", "protocol",
        "protocol_manifest", "split", "task_variations", "max_steps",
        "environment_step_timeout_seconds",
    )
    for document in documents:
        for key in contract_keys:
            if document.get(key) != first.get(key):
                raise RuntimeError(f"shard contract mismatch for {key}: {document.get(key)!r}")
        if document.get("split") != "validation":
            raise RuntimeError("only fixed validation shards may be merged")

    rollouts = [item for document in documents for item in document.get("rollouts", [])]
    rollouts.sort(key=lambda item: int(item["seed"]))
    actual_seeds = [int(item["seed"]) for item in rollouts]
    expected_seeds = sorted(args.expected_seeds)
    if actual_seeds != expected_seeds or len(set(actual_seeds)) != len(actual_seeds):
        raise RuntimeError(f"seed coverage mismatch: actual={actual_seeds} expected={expected_seeds}")
    tasks = sorted({str(item["task"]) for item in rollouts})
    task_rates = {
        task: sum(bool(item["success"]) for item in rollouts if item["task"] == task)
        / sum(item["task"] == task for item in rollouts)
        for task in tasks
    }
    payload = {key: first.get(key) for key in contract_keys}
    payload.update({
        "seed_base": min(expected_seeds),
        "episodes_per_task": len(expected_seeds) // len(tasks),
        "completed_rollouts": len(rollouts),
        "expected_rollouts": len(expected_seeds),
        "evaluation_complete": True,
        "overall_mean_success_rate": sum(bool(item["success"]) for item in rollouts) / len(rollouts),
        "per_task_success_rate": task_rates,
        "rollouts": rollouts,
        "independent_simulator_per_seed": True,
        "shard_sources": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in args.sources
        ],
        "timeout_semantics": "episode error/failure; timed-out seeds are not retried",
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "sha256": sha256(args.output),
        "seeds": actual_seeds,
        "successes": sum(bool(item["success"]) for item in rollouts),
        "trials": len(rollouts),
    }, indent=2))


if __name__ == "__main__":
    main()
