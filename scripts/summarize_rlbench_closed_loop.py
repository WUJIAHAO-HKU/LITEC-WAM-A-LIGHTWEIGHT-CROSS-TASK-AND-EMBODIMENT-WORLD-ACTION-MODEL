#!/usr/bin/env python3
"""Summarize official-oracle RLBench rollout JSON without changing its semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    if trials <= 0:
        return [0.0, 0.0]
    probability = successes / trials
    denominator = 1.0 + z * z / trials
    center = (probability + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(
            probability * (1.0 - probability) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return [max(0.0, center - radius), min(1.0, center + radius)]


def latency_summary(rollouts: list[dict], field: str) -> dict:
    records = [item.get(field, {}) for item in rollouts if item.get(field)]
    counts = [int(item.get("count", 0)) for item in records]
    total_count = sum(counts)
    total_ms = sum(float(item.get("total", 0.0)) for item in records)
    p50_values = [float(item["p50"]) for item in records if "p50" in item]
    p95_values = [float(item["p95"]) for item in records if "p95" in item]
    max_values = [float(item["max"]) for item in records if "max" in item]
    return {
        "count": total_count,
        "weighted_mean_ms": total_ms / total_count if total_count else None,
        "median_rollout_p50_ms": statistics.median(p50_values) if p50_values else None,
        "median_rollout_p95_ms": statistics.median(p95_values) if p95_values else None,
        "max_rollout_p95_ms": max(p95_values) if p95_values else None,
        "max_ms": max(max_values) if max_values else None,
    }


def optional_mean(rollouts: list[dict], field: str) -> float | None:
    """Average a rollout field when present, preserving unknown legacy metrics."""
    values = [float(item[field]) for item in rollouts if item.get(field) is not None]
    return statistics.fmean(values) if values else None


def summarize(source: Path) -> dict:
    raw = json.loads(source.read_text())
    if raw.get("benchmark") != "rlbench":
        raise ValueError("input is not an RLBench result")
    if raw.get("split") != "validation":
        raise ValueError("only fixed development-validation results may be summarized here")
    rollouts = raw.get("rollouts", [])
    if not rollouts:
        raise ValueError("result has no rollouts")
    seed_base = int(raw.get("seed_base", -1))
    if seed_base < 740000 or seed_base >= 750000:
        raise ValueError(f"unexpected development seed base: {seed_base}")

    by_task: dict[str, list[dict]] = defaultdict(list)
    for item in rollouts:
        by_task[str(item["task"])].append(item)

    per_task = {}
    for task in sorted(by_task):
        task_rollouts = by_task[task]
        successes = sum(bool(item.get("success")) for item in task_rollouts)
        trials = len(task_rollouts)
        per_task[task] = {
            "successes": successes,
            "trials": trials,
            "success_rate": successes / trials,
            "wilson_95": wilson_interval(successes, trials),
            "errors": sum(item.get("error") is not None for item in task_rollouts),
            "mean_steps": optional_mean(task_rollouts, "steps"),
            "mean_rollout_wall_seconds": optional_mean(
                task_rollouts, "rollout_wall_seconds"
            ),
            "policy_act_latency_ms": latency_summary(
                task_rollouts, "policy_act_latency_ms"
            ),
        }

    macro_rate = statistics.fmean(item["success_rate"] for item in per_task.values())
    micro_successes = sum(item["successes"] for item in per_task.values())
    micro_trials = sum(item["trials"] for item in per_task.values())
    return {
        "schema": "sparseroute-wam.rlbench-closed-loop-summary.v1",
        "source": str(source.resolve()),
        "source_sha256": file_sha256(source),
        "benchmark": raw["benchmark"],
        "protocol": raw.get("protocol"),
        "split": raw["split"],
        "seed_base": seed_base,
        "sealed_test_used": False,
        "success_semantics": "RLBench official reward/success oracle",
        "tasks": sorted(per_task),
        "macro_success_rate": macro_rate,
        "micro_successes": micro_successes,
        "micro_trials": micro_trials,
        "micro_success_rate": micro_successes / micro_trials,
        "micro_wilson_95": wilson_interval(micro_successes, micro_trials),
        "errors": sum(item["errors"] for item in per_task.values()),
        "policy_act_latency_ms": latency_summary(rollouts, "policy_act_latency_ms"),
        "environment_step_latency_ms": latency_summary(
            rollouts, "environment_step_latency_ms"
        ),
        "per_task": per_task,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = summarize(args.result)
    encoded = json.dumps(payload, indent=2) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(encoded)
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
