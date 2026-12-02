#!/usr/bin/env python3
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = (20260834, 20260835, 20260836, 20260837)
FAMILIES = {
    "baseline": "phase9_four_suite_baseline_w0p02_h776_seed{seed}",
    "action_route_w0p02": "phase9_four_suite_action_route_w0p02_h776_seed{seed}",
    "action_route_w0p05": "phase9_four_suite_action_route_w0p05_h776_seed{seed}",
}

comparison = json.loads(
    (ROOT / "results" / "phase9_four_suite_controlled_comparison.json").read_text()
)
variants = {}
for name, pattern in FAMILIES.items():
    rows = []
    for seed in SEEDS:
        root = ROOT / "results" / pattern.format(seed=seed)
        train = json.loads((root / "result.json").read_text())
        openloop = json.loads((root / "openloop_test512.json").read_text())
        checkpoint = root / "model_final.pt"
        rows.append({
            "seed": seed,
            "total_parameters": int(openloop["parameter_counts"]["total"]),
            "estimated_active_parameters": int(
                openloop["parameter_counts"]["estimated_active"]
            ),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "peak_gpu_gib": max(float(row["peak_gib"]) for row in train["memory"]),
            "action_mae_raw": float(
                openloop["metrics"]["continuous_action_mae_raw"]
            ),
            "gripper_sign_accuracy": float(
                openloop["metrics"]["gripper_sign_accuracy"]
            ),
            "world_phase_accuracy": float(openloop["metrics"]["phase_accuracy"]),
            "policy_phase_accuracy": openloop["metrics"].get(
                "policy_phase_accuracy"
            ),
        })
    variants[name] = {
        "rows": rows,
        "total_parameters": rows[0]["total_parameters"],
        "estimated_active_parameters": rows[0]["estimated_active_parameters"],
        "mean_checkpoint_bytes": statistics.mean(
            row["checkpoint_bytes"] for row in rows
        ),
        "mean_peak_gpu_gib": statistics.mean(row["peak_gpu_gib"] for row in rows),
        "mean_action_mae_raw": statistics.mean(row["action_mae_raw"] for row in rows),
        "mean_gripper_sign_accuracy": statistics.mean(
            row["gripper_sign_accuracy"] for row in rows
        ),
        "closedloop_success_rate": comparison["variants"][name][
            "pooled_success_rate"
        ],
    }

baseline = variants["baseline"]
for name in ("action_route_w0p02", "action_route_w0p05"):
    row = variants[name]
    row["vs_baseline"] = {
        "success_rate_delta": (
            row["closedloop_success_rate"] - baseline["closedloop_success_rate"]
        ),
        "total_parameter_delta": row["total_parameters"] - baseline["total_parameters"],
        "active_parameter_delta": (
            row["estimated_active_parameters"]
            - baseline["estimated_active_parameters"]
        ),
        "peak_gpu_gib_delta": row["mean_peak_gpu_gib"] - baseline["mean_peak_gpu_gib"],
    }

result = {
    "schema": "sparseroute-wam.phase9-four-suite-pareto.v1",
    "variants": variants,
}
output = ROOT / "results" / "phase9_four_suite_pareto.json"
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({
    name: {
        "success_rate": row["closedloop_success_rate"],
        "total_parameters": row["total_parameters"],
        "active_parameters": row["estimated_active_parameters"],
        "peak_gpu_gib": row["mean_peak_gpu_gib"],
    }
    for name, row in variants.items()
}, sort_keys=True))
