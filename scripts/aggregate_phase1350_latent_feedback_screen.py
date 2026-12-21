#!/usr/bin/env python3
"""Aggregate frozen-core latent-feedback open-loop screening results."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
MODES = ("latent", "zero", "shuffled")


def main() -> None:
    rows = {}
    for mode in MODES:
        path = ROOT / "results" / f"phase1350_latent_feedback_{mode}_seed20260829" / "result.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows[mode] = {
            "adapter_parameters": payload["adapter_parameters"],
            "active_parameter_overhead_percent": payload["active_parameter_overhead_percent"],
            **payload["validation_after"],
        }
    baseline_mse = rows["latent"]["base_mse"]
    if any(abs(row["base_mse"] - baseline_mse) > 1e-12 for row in rows.values()):
        raise ValueError("base proposals are not paired")
    result = {
        "schema": "ei-wam.phase1350-latent-feedback-screen.v1",
        "protocol": {
            "base_seed": 20260829,
            "training_steps": 3000,
            "validation_windows": rows["latent"]["windows"],
            "frozen_shared_core": True,
            "paired_proposals": True,
        },
        "baseline_mse": baseline_mse,
        "variants": rows,
        "latent_vs_context_only_corrected_mse_delta_percent": 100.0 * (
            rows["latent"]["corrected_mse"] / rows["zero"]["corrected_mse"] - 1.0
        ),
    }
    output = ROOT / "results" / "phase1350_latent_feedback_screen_summary.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
