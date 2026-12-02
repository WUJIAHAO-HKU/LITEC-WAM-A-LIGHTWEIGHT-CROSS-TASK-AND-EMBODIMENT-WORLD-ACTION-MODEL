#!/usr/bin/env python3
import argparse
import json
import math
import random
from pathlib import Path


def load_rollouts(path: Path):
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = {}
    for suite_name in ("libero_spatial", "libero_goal"):
        suite = document.get(suite_name)
        if not suite:
            continue
        for task in suite["tasks"]:
            task_id = int(task["task_id"])
            for rollout in task["rollouts"]:
                key = (suite_name, task_id, int(rollout["initial_state_index"]))
                if key in rows:
                    raise RuntimeError(f"duplicate rollout key: {key}")
                rows[key] = bool(rollout["success"])
    return rows


def wilson(successes: int, trials: int, z: float = 1.959963984540054):
    if trials == 0:
        return [None, None]
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) / denominator
    return [center - radius, center + radius]


def mcnemar_exact(baseline_only: int, candidate_only: int):
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = min(baseline_only, candidate_only)
    probability = sum(math.comb(discordant, k) for k in range(tail + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * probability)


def paired_bootstrap_delta(pairs, samples=20000, seed=20260830):
    if not pairs:
        return [None, None]
    rng = random.Random(seed)
    n = len(pairs)
    deltas = []
    for _ in range(samples):
        total = 0
        for _ in range(n):
            baseline, candidate = pairs[rng.randrange(n)]
            total += int(candidate) - int(baseline)
        deltas.append(total / n)
    deltas.sort()
    return [deltas[int(0.025 * (samples - 1))], deltas[int(0.975 * (samples - 1))]]


def summarize(pairs):
    n = len(pairs)
    baseline_successes = sum(int(baseline) for baseline, _ in pairs)
    candidate_successes = sum(int(candidate) for _, candidate in pairs)
    baseline_only = sum(baseline and not candidate for baseline, candidate in pairs)
    candidate_only = sum(candidate and not baseline for baseline, candidate in pairs)
    return {
        "trials": n,
        "baseline_successes": baseline_successes,
        "baseline_rate": baseline_successes / n if n else None,
        "baseline_wilson95": wilson(baseline_successes, n),
        "candidate_successes": candidate_successes,
        "candidate_rate": candidate_successes / n if n else None,
        "candidate_wilson95": wilson(candidate_successes, n),
        "absolute_delta": (candidate_successes - baseline_successes) / n if n else None,
        "paired_delta_bootstrap95": paired_bootstrap_delta(pairs),
        "candidate_only_wins": candidate_only,
        "baseline_only_wins": baseline_only,
        "paired_ties": n - candidate_only - baseline_only,
        "mcnemar_exact_p": mcnemar_exact(baseline_only, candidate_only),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/phase35_powered_compare_states7_26")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    baseline = {}
    candidate = {}
    for suite_file in ("spatial.json", "goal.json"):
        baseline.update(load_rollouts(root / "baseline" / suite_file))
        candidate.update(load_rollouts(root / "candidate" / suite_file))
    if set(baseline) != set(candidate):
        missing_candidate = sorted(set(baseline) - set(candidate))
        missing_baseline = sorted(set(candidate) - set(baseline))
        raise RuntimeError(
            f"paired key mismatch: missing_candidate={missing_candidate[:5]}, "
            f"missing_baseline={missing_baseline[:5]}"
        )

    grouped = {}
    all_pairs = []
    for key in sorted(baseline):
        suite_name, task_id, _ = key
        pair = (baseline[key], candidate[key])
        grouped.setdefault((suite_name, task_id), []).append(pair)
        all_pairs.append(pair)

    result = {
        "schema_version": "phase35-powered-paired-analysis-v1",
        "states": list(range(7, 27)),
        "tasks": {
            f"{suite_name}:task{task_id}": summarize(pairs)
            for (suite_name, task_id), pairs in sorted(grouped.items())
        },
        "aggregate": summarize(all_pairs),
    }
    output = Path(args.output) if args.output else root / "paired_analysis.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
