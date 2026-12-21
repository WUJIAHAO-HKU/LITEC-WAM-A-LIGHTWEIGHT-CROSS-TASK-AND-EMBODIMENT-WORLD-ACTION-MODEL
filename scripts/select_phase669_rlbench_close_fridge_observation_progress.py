#!/usr/bin/env python3
"""Select CloseFridge progress estimator only on episodes 64--71."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase669_rlbench_close_fridge_observation_progress"
SEEDS = (20260929, 20260930, 20261001)


def main() -> None:
    rows = []
    for seed in SEEDS:
        directory = OUT / f"seed_{seed}" / "progress"
        summary = json.loads((directory / "summary.json").read_text())
        rows.append({
            "seed": seed,
            "best_macro_mae": float(summary["best_macro_mae"]),
            "checkpoint": str(directory / "route_best.pt"),
        })
    selected = min(rows, key=lambda row: (row["best_macro_mae"], row["seed"]))
    destination = OUT / "selected"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "route_best.pt.tmp"
    shutil.copy2(selected["checkpoint"], temporary)
    os.replace(temporary, destination / "route_best.pt")
    payload = {
        "schema": "sparseroute-wam.rlbench-phase669-close-fridge-progress-selection.v1",
        "task": "close_fridge",
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "official_validation_used": False,
        "sealed_test_used": False,
        "shared_adapter_frozen": True,
        "candidates": rows,
        "selected": selected,
    }
    temporary_summary = destination / "summary.json.tmp"
    temporary_summary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary_summary, destination / "summary.json")


if __name__ == "__main__":
    main()
