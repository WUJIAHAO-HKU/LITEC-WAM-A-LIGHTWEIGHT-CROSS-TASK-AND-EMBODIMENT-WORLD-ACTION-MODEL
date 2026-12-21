#!/usr/bin/env python3
"""Resume Phase1065 from task four after a GPU-contention worker startup OOM."""

from __future__ import annotations

import run_phase1065_rlbench_strict_composite_v33 as base


runner = base.runner
runner.TASKS = runner.TASKS[3:]
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1065b-strict-composite-v33-resume.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1065b_resume": {
        "completed_prefix_source": "results/phase1065_rlbench_strict_composite_v33",
        "completed_prefix_tasks": ["reach_target", "close_box", "close_microwave"],
        "resume_reason": "worker startup CUDA OOM caused by external GPU contention",
        "resume_tasks": list(runner.TASKS),
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
