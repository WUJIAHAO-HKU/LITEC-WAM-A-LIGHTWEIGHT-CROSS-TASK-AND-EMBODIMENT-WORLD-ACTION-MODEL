#!/usr/bin/env python3
"""Selection-only weak-task closed-loop check for frame-1 EI-WAM."""

from __future__ import annotations

import run_phase1422_rlbench_pure_wam_replan1_weak2_selection as selection


runner = selection.runner
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1427-frame1-weak2-selection.v1"
runner.POLICY_METADATA_EXTRA["temporal_cadence_alignment"] = (
    "training frame_interval=1; one action per simulator step"
)


if __name__ == "__main__":
    runner.main()
