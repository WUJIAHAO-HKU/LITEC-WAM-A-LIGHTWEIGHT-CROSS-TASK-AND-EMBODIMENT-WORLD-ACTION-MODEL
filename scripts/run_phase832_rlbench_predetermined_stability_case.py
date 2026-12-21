#!/usr/bin/env python3
"""Run one predetermined phase829 stability case without replacing source scores."""

from __future__ import annotations

import os

import run_phase829_rlbench_strict_composite_v26_taskisolated as base


task = os.environ.get("EIWAM_STABILITY_TASK")
seed_text = os.environ.get("EIWAM_STABILITY_SEED")
if not task or not seed_text:
    raise RuntimeError("EIWAM_STABILITY_TASK and EIWAM_STABILITY_SEED are required")

runner = base.runner
runner.TASKS = (task,)
runner.SEEDS = (int(seed_text),)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase832-predetermined-stability.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase832_predetermined_stability": {
        "task": task,
        "seed": int(seed_text),
        "replaces_source_score": False,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
