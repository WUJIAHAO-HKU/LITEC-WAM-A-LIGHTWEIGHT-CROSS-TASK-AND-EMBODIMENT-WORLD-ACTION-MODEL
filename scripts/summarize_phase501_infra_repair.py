#!/usr/bin/env python3
"""Transparently merge Phase501 raw sealed results with infra-only repairs."""

from __future__ import annotations

import json
import math
from pathlib import Path
import statistics


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PHASE = ROOT / "results/phase501_rlbench_unified_mt15_sealed_test"
RAW = PHASE / "sealed_test"
REPAIR = PHASE / "infrastructure_repair"
TASKS = (
    "plug_charger_in_power_supply",
    "toilet_seat_down",
    "pick_and_lift",
    "open_box",
    "open_microwave",
    "toilet_seat_up",
    "close_box",
    "close_microwave",
    "reach_target",
    "put_umbrella_in_umbrella_stand",
    "take_umbrella_out_of_umbrella_stand",
    "slide_cabinet_open",
    "close_fridge",
    "unplug_charger",
    "open_fridge",
)
SEEDS = tuple(range(750000, 750100))


def path(root: Path, task: str, seed: int) -> Path:
    return root / f"{task}_seed{seed}" / f"{task}.json"


def row(source: Path) -> dict:
    rows = json.loads(source.read_text()).get("rollouts", [])
    if len(rows) != 1:
        raise ValueError(f"expected one rollout in {source}")
    return rows[0]


def infra(item: dict) -> bool:
    return str(item.get("error") or "").startswith("EnvironmentStepTimeoutError:")


def wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> list[float]:
    if trials <= 0:
        return [0.0, 0.0]
    probability = successes / trials
    denominator = 1.0 + z * z / trials
    center = (probability + z * z / (2.0 * trials)) / denominator
    radius = z * math.sqrt(
        probability * (1.0 - probability) / trials
        + z * z / (4.0 * trials * trials)
    ) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def latency_summary(rollouts: list[dict], field: str) -> dict:
    records = [item.get(field, {}) for item in rollouts if item.get(field)]
    total_count = sum(int(item.get("count", 0)) for item in records)
    total_ms = sum(float(item.get("total", 0.0)) for item in records)
    p50 = [float(item["p50"]) for item in records if "p50" in item]
    p95 = [float(item["p95"]) for item in records if "p95" in item]
    maxima = [float(item["max"]) for item in records if "max" in item]
    return {
        "count": total_count,
        "weighted_mean_ms": total_ms / total_count if total_count else None,
        "median_rollout_p50_ms": statistics.median(p50) if p50 else None,
        "median_rollout_p95_ms": statistics.median(p95) if p95 else None,
        "max_rollout_p95_ms": max(p95) if p95 else None,
        "max_ms": max(maxima) if maxima else None,
    }


def optional_mean(rollouts: list[dict], field: str) -> float | None:
    values = [float(item[field]) for item in rollouts if item.get(field) is not None]
    return statistics.fmean(values) if values else None


def main() -> None:
    expected_repairs = []
    for task in TASKS:
        for seed in SEEDS:
            if infra(row(path(RAW, task, seed))):
                expected_repairs.append((task, seed))
    missing_repairs = [
        (task, seed) for task, seed in expected_repairs
        if not path(REPAIR, task, seed).exists()
    ]
    if missing_repairs:
        raise RuntimeError(
            f"infrastructure repair pass is incomplete: "
            f"{len(missing_repairs)}/{len(expected_repairs)} results missing"
        )

    per_task = {}
    provenance = []
    all_scoreable_rows = []
    for task in TASKS:
        raw_successes = final_successes = scoreable = unresolved = policy_errors = 0
        task_scoreable_rows = []
        for seed in SEEDS:
            raw_path = path(RAW, task, seed)
            raw_row = row(raw_path)
            raw_successes += int(bool(raw_row.get("success")))
            chosen_row, chosen_path, chosen_source = raw_row, raw_path, "raw"
            if infra(raw_row):
                repair_path = path(REPAIR, task, seed)
                if repair_path.exists():
                    repair_row = row(repair_path)
                    if not infra(repair_row):
                        chosen_row, chosen_path, chosen_source = repair_row, repair_path, "repair"
                    else:
                        chosen_source = "unresolved_infrastructure"
                else:
                    chosen_source = "missing_repair"
            if infra(chosen_row):
                unresolved += 1
            else:
                scoreable += 1
                final_successes += int(bool(chosen_row.get("success")))
                policy_errors += int(bool(chosen_row.get("error")))
                task_scoreable_rows.append(chosen_row)
                all_scoreable_rows.append(chosen_row)
            provenance.append({
                "task": task,
                "seed": seed,
                "source": chosen_source,
                "result_path": str(chosen_path),
                "success": bool(chosen_row.get("success")),
                "error": chosen_row.get("error"),
            })
        per_task[task] = {
            "raw_successes": raw_successes,
            "raw_trials": len(SEEDS),
            "raw_rate": raw_successes / len(SEEDS),
            "final_successes": final_successes,
            "scoreable_trials": scoreable,
            "unresolved_infrastructure": unresolved,
            "policy_errors": policy_errors,
            "infrastructure_adjusted_rate": final_successes / scoreable if scoreable else None,
            "wilson_95": wilson_interval(final_successes, scoreable),
            "mean_steps": optional_mean(task_scoreable_rows, "steps"),
            "mean_rollout_wall_seconds": optional_mean(
                task_scoreable_rows, "rollout_wall_seconds"
            ),
            "policy_act_latency_ms": latency_summary(
                task_scoreable_rows, "policy_act_latency_ms"
            ),
        }

    raw_successes = sum(x["raw_successes"] for x in per_task.values())
    final_successes = sum(x["final_successes"] for x in per_task.values())
    scoreable = sum(x["scoreable_trials"] for x in per_task.values())
    report = {
        "schema": "sparseroute-wam.rlbench-mt15-v1-transparent-repair-merge.v1",
        "protocol": {
            "selection_split": "sealed_test",
            "sealed_test_seeds": [SEEDS[0], SEEDS[-1]],
            "raw_results_immutable": True,
            "repair_eligibility": "EnvironmentStepTimeoutError only",
            "same_frozen_policy_seed_and_60s_timeout": True,
            "post_test_tuning_allowed": False,
        },
        "raw": {
            "successes": raw_successes,
            "trials": len(TASKS) * len(SEEDS),
            "micro_rate": raw_successes / (len(TASKS) * len(SEEDS)),
            "macro_rate": sum(x["raw_rate"] for x in per_task.values()) / len(TASKS),
        },
        "infrastructure_adjusted": {
            "successes": final_successes,
            "scoreable_trials": scoreable,
            "unresolved_infrastructure": len(TASKS) * len(SEEDS) - scoreable,
            "micro_rate": final_successes / scoreable if scoreable else None,
            "micro_wilson_95": wilson_interval(final_successes, scoreable),
            "macro_rate": sum(
                x["infrastructure_adjusted_rate"] for x in per_task.values()
                if x["infrastructure_adjusted_rate"] is not None
            ) / len(TASKS),
            "policy_act_latency_ms": latency_summary(
                all_scoreable_rows, "policy_act_latency_ms"
            ),
            "environment_step_latency_ms": latency_summary(
                all_scoreable_rows, "environment_step_latency_ms"
            ),
            "mean_rollout_wall_seconds": optional_mean(
                all_scoreable_rows, "rollout_wall_seconds"
            ),
        },
        "per_task": per_task,
        "provenance_file": str(PHASE / "repair_merge_provenance.json"),
    }
    (PHASE / "repair_merge_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    (PHASE / "final_repaired_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
