#!/usr/bin/env python3
import argparse
import json
import math
import random
from pathlib import Path


def load(path: Path, task_id: int):
    d = json.loads(path.read_text(encoding="utf-8"))
    task = next(x for x in d["libero_spatial"]["tasks"] if int(x["task_id"]) == task_id)
    rows = {int(x["initial_state_index"]): bool(x["success"]) for x in task["rollouts"]}
    expected = [0, 1, *range(32, 50)]
    if sorted(rows) != expected:
        raise RuntimeError(f"unexpected states in {path}: {sorted(rows)}")
    return rows


def mcnemar(b, c):
    n = b + c
    if not n:
        return 1.0
    tail = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(tail + 1)) / 2**n)


def bootstrap(pairs, samples=20000, seed=20260830):
    rng = random.Random(seed)
    n = len(pairs)
    values = []
    for _ in range(samples):
        total = 0
        for _ in range(n):
            current, candidate = pairs[rng.randrange(n)]
            total += int(candidate) - int(current)
        values.append(total / n)
    values.sort()
    return [values[int(.025 * (samples - 1))], values[int(.975 * (samples - 1))]]


def summarize(current, candidate):
    states = sorted(current)
    pairs = [(current[s], candidate[s]) for s in states]
    current_success = sum(x for x, _ in pairs)
    candidate_success = sum(y for _, y in pairs)
    current_only = sum(x and not y for x, y in pairs)
    candidate_only = sum(y and not x for x, y in pairs)
    return {
        "trials": len(pairs),
        "current_successes": current_success,
        "candidate_successes": candidate_success,
        "current_rate": current_success / len(pairs),
        "candidate_rate": candidate_success / len(pairs),
        "absolute_delta": (candidate_success - current_success) / len(pairs),
        "candidate_only_wins": candidate_only,
        "current_only_wins": current_only,
        "ties": len(pairs) - candidate_only - current_only,
        "mcnemar_exact_p": mcnemar(current_only, candidate_only),
        "paired_delta_bootstrap95": bootstrap(pairs),
        "merge_eligible": candidate_success > current_success and candidate_only >= current_only,
        "rows": {str(s): {"current": current[s], "candidate": candidate[s]} for s in states},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/phase36_paired_states0_1_32_49")
    args = parser.parse_args()
    root = Path(args.root)
    tasks = {}
    for name, task_id in (("spatial4", 4), ("spatial7", 7)):
        current = load(root / f"{name}_current" / "result.json", task_id)
        candidate = load(root / f"{name}_candidate" / "result.json", task_id)
        tasks[name] = summarize(current, candidate)
    result = {
        "schema_version": "phase36-paired-analysis-v1",
        "states": [0, 1, *range(32, 50)],
        "requested_states": list(range(32, 52)),
        "state_substitution": {
            "reason": "LIBERO task initial-state range is 0..49",
            "invalid_requested": [50, 51],
            "legal_previously_unused_substitutes": [0, 1]
        },
        "tasks": tasks,
        "all_merge_eligible": all(x["merge_eligible"] for x in tasks.values()),
    }
    output = root / "paired_analysis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
