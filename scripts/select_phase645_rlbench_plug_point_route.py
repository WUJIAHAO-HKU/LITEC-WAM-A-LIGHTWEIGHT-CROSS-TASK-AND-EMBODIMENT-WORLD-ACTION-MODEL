#!/usr/bin/env python3
"""Select a Plug PointRoute only from episodes 64--71 action metrics."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase645_rlbench_plug_point_route"
SEEDS = (20260917, 20260918, 20260919)



def main() -> None:
    rows = []
    for seed in SEEDS:
        directory = OUT / f"seed_{seed}"
        summary = json.loads((directory / "summary.json").read_text())
        rows.append({
            "seed": seed,
            "best_selection_score": float(summary["best_selection_score"]),
            "checkpoint": str(directory / "route_best.pt"),
        })
    selected = min(rows, key=lambda row: (row["best_selection_score"], row["seed"]))
    destination = OUT / "selected"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "route_best.pt.tmp"
    shutil.copy2(selected["checkpoint"], temporary)
    os.replace(temporary, destination / "route_best.pt")
    payload = {
        "schema": "sparseroute-wam.rlbench-phase645-plug-point-route-selection.v1",
        "task": "plug_charger_in_power_supply",
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "official_validation_used": False,
        "sealed_test_used": False,
        "candidates": rows,
        "selected": selected,
    }
    temporary_summary = destination / "summary.json.tmp"
    temporary_summary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary_summary, destination / "summary.json")


if __name__ == "__main__":
    main()
