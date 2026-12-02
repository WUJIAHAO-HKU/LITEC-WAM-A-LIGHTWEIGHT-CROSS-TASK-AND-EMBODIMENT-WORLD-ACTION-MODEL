#!/usr/bin/env python3
"""Compare the Phase960 MT15 regression with the Phase913 champion."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper/results")
baseline = json.loads((ROOT / "phase913_rlbench_strict_composite_v28_put_sparse_body/summary.json").read_text())
candidate_root = ROOT / "phase960_rlbench_strict_composite_v30_retrieval_gated_fridge"
candidate = json.loads((candidate_root / "summary.json").read_text())
tasks = sorted(set(baseline["per_task"]) | set(candidate["per_task"]))
per_task_delta = {
    task: int(candidate["per_task"][task]["successes"])
    - int(baseline["per_task"][task]["successes"])
    for task in tasks
}
summary = {
    "schema": "sparseroute-wam.rlbench-phase960-vs-phase913.v1",
    "baseline_successes": int(baseline["successes"]),
    "candidate_successes": int(candidate["successes"]),
    "trials": int(candidate["trials"]),
    "delta_successes": int(candidate["successes"] - baseline["successes"]),
    "per_task_delta": per_task_delta,
    "new_single_model_champion": bool(candidate["successes"] > baseline["successes"]),
    "official_validation_used": False,
    "sealed_test_used": False,
}
(candidate_root / "champion_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
