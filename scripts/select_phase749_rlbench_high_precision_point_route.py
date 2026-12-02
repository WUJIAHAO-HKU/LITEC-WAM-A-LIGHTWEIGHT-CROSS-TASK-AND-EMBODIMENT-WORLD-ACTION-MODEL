#!/usr/bin/env python3
"""Select high-precision Plug/Put PointRoute heads using only episodes 64--71.

Horizon-2 and horizon-4 errors are not directly comparable because they predict
different amounts of future motion.  Select the best seed independently inside
each horizon; online calibration decides between horizons later.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
OUT = ROOT / "results/phase749_rlbench_high_precision_point_route"
TASKS = {
    "plug": "plug_charger_in_power_supply",
    "put": "put_umbrella_in_umbrella_stand",
}


def main() -> None:
    for short, task in TASKS.items():
        rows = []
        for summary_path in sorted(OUT.glob(f"{short}_h*/seed_*/summary.json")):
            summary = json.loads(summary_path.read_text())
            rows.append({
                "task": task,
                "variant": summary_path.parents[1].name,
                "seed": int(summary_path.parent.name.split("_")[-1]),
                "best_selection_score": float(summary["best_selection_score"]),
                "translation_mae_m": float(
                    summary["best_metrics"]["per_task"][task]["translation_mae_m"]
                ),
                "rotation_mae_rad": float(
                    summary["best_metrics"]["per_task"][task][
                        "rotation_axis_angle_mae_rad"
                    ]
                ),
                "checkpoint": str(summary_path.parent / "route_best.pt"),
            })
        if len(rows) != 4:
            raise RuntimeError(f"expected four completed {task} candidates, found {len(rows)}")
        for variant in (f"{short}_h2", f"{short}_h4"):
            peers = [row for row in rows if row["variant"] == variant]
            if len(peers) != 2:
                raise RuntimeError(f"expected two completed {variant} candidates, found {len(peers)}")
            selected = min(peers, key=lambda row: (row["best_selection_score"], row["seed"]))
            destination = OUT / f"selected_{variant}"
            destination.mkdir(parents=True, exist_ok=True)
            temporary_checkpoint = destination / "route_best.pt.tmp"
            shutil.copy2(selected["checkpoint"], temporary_checkpoint)
            os.replace(temporary_checkpoint, destination / "route_best.pt")
            payload = {
                "schema": f"sparseroute-wam.rlbench-phase749-{variant}-selection.v2",
                "task": task,
                "horizon": int(variant.rsplit("h", 1)[-1]),
                "optimization_episode_indices": [0, 63],
                "offline_selection_episode_indices": [64, 71],
                "official_validation_used": False,
                "sealed_test_used": False,
                "candidates": peers,
                "selected": selected,
            }
            temporary_summary = destination / "summary.json.tmp"
            temporary_summary.write_text(json.dumps(payload, indent=2) + "\n")
            os.replace(temporary_summary, destination / "summary.json")


if __name__ == "__main__":
    main()
