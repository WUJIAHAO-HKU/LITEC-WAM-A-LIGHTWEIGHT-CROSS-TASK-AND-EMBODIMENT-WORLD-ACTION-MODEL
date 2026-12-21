#!/usr/bin/env python3
"""Selection-only closed-loop test of the trained all-step-gripper WAM."""

from __future__ import annotations

import run_phase1422_rlbench_pure_wam_replan1_weak2_selection as selection


runner = selection.runner
runner.policy_command = selection.original_policy_command
runner.POLICY_METADATA_EXTRA["chunk_exec_steps"] = 4
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1424-allstep-gripper-selection.v1"


if __name__ == "__main__":
    runner.main()
