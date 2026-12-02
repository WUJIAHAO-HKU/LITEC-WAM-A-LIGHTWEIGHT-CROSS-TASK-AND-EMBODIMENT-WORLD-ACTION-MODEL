#!/usr/bin/env python3
"""Fit a sparse action-branch gate from train-only closed-loop rewards.

This is an empirical-Bayes task-conditioned gate, not a hand-written task
whitelist. Unobserved tasks retain the frozen-WAM prior and are not counted
as validated PointRoute tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def logit_probability(successes: int, trials: int) -> float:
    # Jeffreys prior gives finite odds even with 0/4 or 4/4 outcomes.
    return math.log((successes + 0.5) / (trials - successes + 0.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-rewards", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--point-route", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--unobserved-logit", type=float, default=-10.0)
    args = parser.parse_args()
    rewards = json.loads(args.train_rewards.read_text())
    if (rewards.get("schema") != "sparseroute-wam.rlbench-unified-point-route-gate.v1"
            or rewards.get("split") != "train"
            or set(rewards.get("branches", [])) != {"point", "wam"}
            or rewards.get("official_validation_used") is not False
            or rewards.get("sealed_test_used") is not False
            or rewards.get("errors") != 0):
        raise ValueError("branch rewards must be complete train-only paired rollouts")
    adapter = torch.load(args.adapter, map_location="cpu")
    route = torch.load(args.point_route, map_location="cpu")
    tasks = list(adapter["tasks"])
    if list(route["tasks"]) != tasks:
        raise ValueError("adapter and PointRoute task vocabulary differ")
    if route.get("source_split") != "train" or route.get("validation_data_used") is not False:
        raise ValueError("PointRoute lacks train-only fit provenance")
    logits = torch.full((len(tasks),), float(args.unobserved_logit), dtype=torch.float32)
    evidence = {}
    for task, rows in rewards["per_task"].items():
        if task not in route["enabled_tasks"]:
            raise ValueError(f"PointRoute was not fitted for {task}")
        point = rows["point"]
        wam = rows["wam"]
        if (point["trials"] != wam["trials"] or point["trials"] < 2
                or point["errors"] or wam["errors"]):
            raise ValueError(f"unpaired or incomplete train rewards: {task}")
        score = (logit_probability(point["successes"], point["trials"])
                 - logit_probability(wam["successes"], wam["trials"]))
        logits[tasks.index(task)] = score
        evidence[task] = {"point": point, "wam": wam,
                          "point_minus_wam_log_odds": score,
                          "selected_branch": "point" if score > 0 else "wam"}
    payload = {
        "schema": "sparseroute-wam.rlbench-learned-action-branch-gate.v1",
        "tasks": tasks,
        "route_logit_by_task": logits,
        "adapter_sha256": sha256(args.adapter),
        "point_route_sha256": sha256(args.point_route),
        "source_split": "train",
        "training_rewards": str(args.train_rewards.resolve()),
        "gate_training_method": "Jeffreys-smoothed paired closed-loop train reward log-odds",
        "training_max_steps": rewards["runtime_configuration"]["max_steps"],
        "unobserved_task_prior_logit": float(args.unobserved_logit),
        "evidence": evidence,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(payload, args.output)
    print(json.dumps({"gate": str(args.output), "evidence": evidence,
                      "unobserved_tasks": sorted(set(tasks) - set(evidence)),
                      "official_validation_used": False,
                      "sealed_test_used": False}, indent=2))


if __name__ == "__main__":
    main()
