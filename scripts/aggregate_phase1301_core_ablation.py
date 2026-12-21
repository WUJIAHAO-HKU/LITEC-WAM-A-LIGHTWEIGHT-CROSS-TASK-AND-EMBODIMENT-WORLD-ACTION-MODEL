#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = tuple(range(20260829, 20260835))


def exact_sign_flip(values: list[float]) -> float:
    observed = abs(sum(values) / len(values))
    exceed = 0
    for mask in range(1 << len(values)):
        candidate = sum(
            value if mask & (1 << index) else -value
            for index, value in enumerate(values)
        ) / len(values)
        exceed += abs(candidate) >= observed - 1e-12
    return exceed / (1 << len(values))


def collect_new(variant: str) -> dict:
    per_seed = []
    for seed in SEEDS:
        path = ROOT / "results" / f"phase1301_core_ablation_{variant}_h776_seed{seed}_closedloop" / "result.json"
        payload = json.loads(path.read_text())
        rows = [
            rollout
            for suite_name in ("libero_spatial", "libero_object")
            for task in payload[suite_name]["tasks"]
            for rollout in task["rollouts"]
        ]
        if len(rows) != 20:
            raise RuntimeError(f"{path} has {len(rows)} rollouts")
        per_seed.append(sum(bool(row["success"]) for row in rows))
    return {
        "successes": sum(per_seed), "trials": 120,
        "rate": sum(per_seed) / 120, "per_seed_successes": per_seed,
    }


def new_openloop(variant: str) -> dict:
    rows = []
    for seed in SEEDS:
        path = ROOT / "results" / f"phase1300_core_ablation_{variant}_h776_seed{seed}" / "openloop_test512.json"
        rows.append(json.loads(path.read_text())["metrics"])
    keys = ("continuous_action_mae_raw", "gripper_sign_accuracy", "frame_l1")
    return {key: sum(float(row[key]) for row in rows) / len(rows) for key in keys}


def parameter_counts(path: Path) -> dict:
    result = json.loads(path.read_text())
    return result["parameter_counts"]


def main() -> None:
    matched = json.loads((ROOT / "results/phase6_matched_closedloop_summary.json").read_text())["summary"]
    matched_open = json.loads((ROOT / "results/phase6_matched_openloop_summary.json").read_text())["summary"]
    rows = {
        "dense": {
            "successes": matched["dense"]["pooled_successes"],
            "trials": matched["dense"]["pooled_trials"],
            "rate": matched["dense"]["mean_success_rate"],
            "per_seed_successes": matched["dense"]["per_seed_successes"],
        },
        "top2": {
            "successes": matched["total_matched"]["pooled_successes"],
            "trials": matched["total_matched"]["pooled_trials"],
            "rate": matched["total_matched"]["mean_success_rate"],
            "per_seed_successes": matched["total_matched"]["per_seed_successes"],
        },
        "top1": collect_new("top1"),
        "action_only": collect_new("action_only"),
    }
    reference = rows["top2"]["per_seed_successes"]
    rows["dense"]["open_loop"] = {
        key: matched_open["dense"][key]["mean"]
        for key in ("continuous_action_mae_raw", "gripper_sign_accuracy", "frame_l1")
    }
    rows["top2"]["open_loop"] = {
        key: matched_open["total_matched"][key]["mean"]
        for key in ("continuous_action_mae_raw", "gripper_sign_accuracy", "frame_l1")
    }
    rows["top1"]["open_loop"] = new_openloop("top1")
    rows["action_only"]["open_loop"] = new_openloop("action_only")
    rows["dense"]["parameter_counts"] = parameter_counts(
        ROOT / "results/phase4_formal_dualview_dense_100k_windows_seed20260829/result.json"
    )
    rows["top2"]["parameter_counts"] = parameter_counts(
        ROOT / "results/phase6_formal_dualview_sparse_total_matched_h776_100k_windows_seed20260829/result.json"
    )
    rows["top1"]["parameter_counts"] = parameter_counts(
        ROOT / "results/phase1300_core_ablation_top1_h776_seed20260829/result.json"
    )
    rows["action_only"]["parameter_counts"] = parameter_counts(
        ROOT / "results/phase1300_core_ablation_action_only_h776_seed20260829/result.json"
    )
    for name, row in rows.items():
        differences = [(a - b) / 20 for a, b in zip(row["per_seed_successes"], reference)]
        row["difference_vs_top2_percentage_points"] = 100 * sum(differences) / len(differences)
        row["paired_exact_sign_flip_p_vs_top2"] = exact_sign_flip(differences)
    output = {
        "schema": "sparseroute-wam.phase1301-core-ablation.v1",
        "protocol": {
            "benchmark": "LIBERO Spatial+Object",
            "tasks": 20, "trials_per_task_per_seed": 1,
            "initial_state_index": 0, "max_steps": 300,
            "seeds": list(SEEDS), "training_windows": 100000,
            "training_updates": 12500, "batch_size": 8,
            "hidden": 776, "experts": 8,
        },
        "rows": rows,
        "interpretation_boundary": (
            "Matched controlled mechanism study; not the final five-task LIBERO score. "
            "Top-2 is the phase6 total-parameter-matched sparse reference."
        ),
    }
    path = ROOT / "results/phase1301_core_ablation_summary.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
