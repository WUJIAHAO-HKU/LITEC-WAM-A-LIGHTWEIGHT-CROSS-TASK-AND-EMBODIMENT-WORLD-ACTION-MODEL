#!/usr/bin/env python3
"""Task-agnostic policy-visible observation traces on two selection trials."""

from __future__ import annotations

import shlex

import run_phase1427_rlbench_frame1_weak2_selection as selection


runner = selection.runner
runner.SEEDS = (730066,)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1428-frame1-trace-selection.v1"
runner.POLICY_METADATA_EXTRA["offline_selection_episode_indices_used"] = [66]
runner.POLICY_METADATA_EXTRA["observation_trace_enabled"] = True
original_evaluation_shell = runner.evaluation_shell


def evaluation_shell(task, seed, port, display, shard):
    trace_dir = shard / "observation_trace"
    return (
        "export EIWAM_RLBENCH_OBSERVATION_TRACE_DIR="
        + shlex.quote(str(trace_dir))
        + " && export EIWAM_RLBENCH_OBSERVATION_TRACE_STRIDE=4 && "
        + original_evaluation_shell(task, seed, port, display, shard)
    )


runner.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    runner.main()
