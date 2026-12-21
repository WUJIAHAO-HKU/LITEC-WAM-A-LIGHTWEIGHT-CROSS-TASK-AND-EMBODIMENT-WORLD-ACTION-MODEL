#!/usr/bin/env python3
"""Focused fixed-state probe for a 1 cm train-arc splice continuation."""

from __future__ import annotations

import shlex

import run_phase897_rlbench_open_fridge_fixed_baseline as base


TASK = "open_fridge"
runner = base.runner
runner.TASKS = (TASK,)
runner.SEEDS = (730066,)
STATE_BANK = runner.ROOT / "results/phase882_rlbench_open_fridge_selection_state_bank"
parent_policy_command = base.runner.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-open-fridge-progress-route-splice",
        "--trajectory-route-open-fridge-progress-route-splice-max-shift",
        "0.50",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-fallback",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-threshold",
        "0.12",
        "--trajectory-route-open-fridge-progress-splice-contact-loss-window",
        "4",
        "--trajectory-route-open-fridge-arc-extension",
        "0.01",
    ]


def evaluation_shell(task, seed, port, display, shard):
    return base.parent_evaluation_shell(task, seed, port, display, shard) + (
        " --state-bank-root " + shlex.quote(str(STATE_BANK))
    )


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase947-open-fridge-splice-arc1cm-probe.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase947_contact_aware_progress_splice_arc1cm_probe": {
        "state_bank": str(STATE_BANK),
        "selection_episode_indices": [64, 71],
        "maximum_train_episode_index": 63,
        "contact_loss_progress_margin": 0.12,
        "contact_loss_consecutive_observations": 4,
        "maximum_route_coordinate_alignment_m": 0.50,
        "train_route_hinge_arc_extension_m": 0.01,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
