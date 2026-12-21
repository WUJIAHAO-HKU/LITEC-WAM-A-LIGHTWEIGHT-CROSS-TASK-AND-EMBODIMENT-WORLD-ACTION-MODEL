"""Report paired RLBench gate outcomes without treating incomplete runs as scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SEEDS = tuple(range(730072, 730080))


def result(root: Path, task: str, seed: int) -> dict | None:
    path = root / "closed_loop_gate" / f"{task}_seed{seed}" / f"{task}.json"
    if not path.is_file():
        return None
    rows = json.loads(path.read_text()).get("rollouts", [])
    if len(rows) != 1:
        raise ValueError(f"expected exactly one rollout in {path}")
    row = rows[0]
    if row.get("initial_observation_fingerprint") is None:
        raise ValueError(f"missing initial-observation fingerprint in {path}")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, action="append", required=True)
    parser.add_argument("--tasks", nargs="+", default=None)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported RLBench EI-WAM manifest")
    tasks = args.tasks or manifest["tasks"]
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in manifest["tasks"] for task in tasks):
        raise ValueError("tasks must be a distinct subset of the locked manifest vocabulary")
    per_task = {}
    for task in tasks:
        paired = []
        for seed in SEEDS:
            baseline = result(args.baseline_root, task, seed)
            candidates = [row for root in args.candidate_root
                          if (row := result(root, task, seed)) is not None]
            if len(candidates) > 1:
                raise ValueError(f"duplicate candidate results for {task} seed {seed}")
            candidate = candidates[0] if candidates else None
            if baseline is None or candidate is None:
                continue
            if baseline["initial_observation_fingerprint"] != candidate["initial_observation_fingerprint"]:
                raise ValueError(f"initial observations differ for {task} seed {seed}")
            paired.append((seed, baseline, candidate))
        base_successes = sum(bool(base["success"]) for _, base, _ in paired)
        candidate_successes = sum(bool(candidate["success"]) for _, _, candidate in paired)
        per_task[task] = {
            "paired_seeds": [seed for seed, _, _ in paired],
            "paired_trials": len(paired),
            "complete": len(paired) == len(SEEDS),
            "baseline_successes": base_successes,
            "candidate_successes": candidate_successes,
            "candidate_wins": sum(not base["success"] and candidate["success"]
                                  for _, base, candidate in paired),
            "candidate_losses": sum(base["success"] and not candidate["success"]
                                    for _, base, candidate in paired),
            "baseline_errors": sum(base.get("error") is not None for _, base, _ in paired),
            "candidate_errors": sum(candidate.get("error") is not None
                                    for _, _, candidate in paired),
        }
    complete = all(row["complete"] for row in per_task.values())
    output = {
        "schema": "sparseroute-wam.rlbench-paired-gate-report.v1",
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "tasks": list(tasks),
        "complete": complete,
        "per_task": per_task,
        "macro_baseline_success_rate": (
            sum(row["baseline_successes"] / len(SEEDS) for row in per_task.values()) / len(tasks)
            if complete else None
        ),
        "macro_candidate_success_rate": (
            sum(row["candidate_successes"] / len(SEEDS) for row in per_task.values()) / len(tasks)
            if complete else None
        ),
        "incomplete_results_are_not_success_rates": not complete,
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
