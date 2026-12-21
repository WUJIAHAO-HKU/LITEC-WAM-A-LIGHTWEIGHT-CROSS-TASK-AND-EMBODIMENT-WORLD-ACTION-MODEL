#!/usr/bin/env python3
"""Select Plug and Put progress heads only on offline episodes 64--71."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SPECS = (
    ("plug_charger_in_power_supply", "phase670_rlbench_plug_observation_progress",
     (20260917, 20260918, 20260919)),
    ("put_umbrella_in_umbrella_stand", "phase671_rlbench_put_observation_progress",
     (20260920, 20260921, 20260922)),
)


def select(task: str, name: str, seeds: tuple[int, ...]) -> None:
    root = ROOT / "results" / name
    rows = []
    for seed in seeds:
        directory = root / f"seed_{seed}" / "progress"
        summary = json.loads((directory / "summary.json").read_text())
        rows.append({"seed": seed,
                     "best_macro_mae": float(summary["best_macro_mae"]),
                     "checkpoint": str(directory / "route_best.pt")})
    selected = min(rows, key=lambda row: (row["best_macro_mae"], row["seed"]))
    destination = root / "selected"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "route_best.pt.tmp"
    shutil.copy2(selected["checkpoint"], temporary)
    os.replace(temporary, destination / "route_best.pt")
    payload = {
        "schema": f"sparseroute-wam.rlbench-{name}-selection.v1",
        "task": task,
        "optimization_episode_indices": [0, 63],
        "offline_selection_episode_indices": [64, 71],
        "official_validation_used": False,
        "sealed_test_used": False,
        "shared_adapter_frozen": True,
        "candidates": rows,
        "selected": selected,
    }
    target = destination / "summary.json"
    temporary_summary = target.with_suffix(".json.tmp")
    temporary_summary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary_summary, target)


def main() -> None:
    for spec in SPECS:
        select(*spec)


if __name__ == "__main__":
    main()
