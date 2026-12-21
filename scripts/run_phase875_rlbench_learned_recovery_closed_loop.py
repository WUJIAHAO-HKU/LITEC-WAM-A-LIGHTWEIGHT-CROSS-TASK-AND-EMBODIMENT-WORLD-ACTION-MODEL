#!/usr/bin/env python3
"""Disjoint 72--79 closed-loop gate for accepted OpenFridge recovery."""

from __future__ import annotations

import json
from pathlib import Path

import run_phase873_rlbench_learned_recovery_selection as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
DECISION = ROOT / "results/phase874_rlbench_learned_recovery_pair/decision.json"
decision = json.loads(DECISION.read_text())
if (
    decision.get("schema")
    != "sparseroute-wam.rlbench-phase874-learned-recovery-decision.v1"
    or not decision.get("accepted")
    or decision.get("selection_episode_indices") != [64, 71]
    or decision.get("official_validation_used")
    or decision.get("sealed_test_used")
):
    raise RuntimeError("Phase 874 selection evidence is absent or not protocol-safe")

runner = base.runner
runner.TASKS = ("open_fridge",)
runner.SEEDS = tuple(range(730072, 730080))
runner.policy_command = base.policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase875-open-fridge-recovery-closed-loop.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase875_disjoint_closed_loop_gate": {
        "task": "open_fridge",
        "selection_decision": str(DECISION.relative_to(ROOT)),
        "selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
