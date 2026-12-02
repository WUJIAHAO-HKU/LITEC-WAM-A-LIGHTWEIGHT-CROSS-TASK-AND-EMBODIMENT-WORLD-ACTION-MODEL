#!/usr/bin/env python3
"""Protocol-safe 2-D insertion recovery on fixed PlugCharger states."""

from __future__ import annotations

import shlex

import run_phase714_rlbench_strict_composite_v22 as base


runner = base.runner
runner.TASKS = ("plug_charger_in_power_supply",)
runner.SEEDS = tuple(range(730072, 730080))
parent_policy_command = base.policy_command
parent_evaluation_shell = runner.evaluation_shell
STATE_BANK = runner.ROOT / "results/phase789_rlbench_plug_state_bank"


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-search",
        "--trajectory-route-plug-low-distance-rank1-threshold", "0.35",
        "--trajectory-route-plug-terminal-extension", "0.002",
        "--trajectory-route-plug-insertion-dwell-steps", "12",
        "--trajectory-route-plug-contact-margin-route-indices", "47",
        "--trajectory-route-plug-contact-max-step", "0.030",
        "--trajectory-route-plug-insertion-wiggle", "0.001",
        "--trajectory-route-plug-insertion-wiggle-2d",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase790-plug-statebank-wiggle2d.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase790_protocol_safe_wiggle2d": {
        "state_bank": str(STATE_BANK),
        "source_algorithm": "phase499 bounded 2-D insertion recovery",
        "legacy_route_episode_limit": 79,
        "enforced_route_episode_limit": 63,
        "development_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
