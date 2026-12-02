#!/usr/bin/env python3
"""Selection-only test of one-step replanning for the pure learned EI-WAM."""

from __future__ import annotations

import json
import os

import run_phase509_rlbench_trainonly_pure_wam_gate as runner


runner.TASKS = (
    "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand",
)
runner.SEEDS = (730064, 730065)
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1422-pure-wam-replan1-selection.v1"
original_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = original_policy_command(adapter, port)
    index = command.index("--chunk-exec-steps")
    command[index + 1] = "1"
    return command


runner.policy_command = policy_command
runner.POLICY_METADATA_EXTRA = {
    "chunk_exec_steps": 1,
    "diagnostic_only": True,
    "trajectory_route_enabled": False,
    "task_specific_corrections_enabled": False,
    "hand_authored_servo_enabled": False,
    "offline_selection_episode_indices_used": [64, 65],
    "official_validation_used": False,
    "sealed_test_used": False,
}

original_summarize = runner.summarize


def summarize(adapter, out):
    summary = original_summarize(adapter, out)
    summary["protocol"]["closed_loop_gate_episode_indices"] = [72, 79]
    summary["protocol"]["closed_loop_gate_used"] = False
    summary["protocol"]["offline_selection_used"] = True
    summary["protocol"]["official_validation_used"] = False
    summary["protocol"]["sealed_test_used"] = False
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, out / "summary.json")
    return summary


runner.summarize = summarize


if __name__ == "__main__":
    runner.main()
