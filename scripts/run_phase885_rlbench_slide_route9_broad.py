#!/usr/bin/env python3
"""Fixed-state SlideCabinet route-9 broad RGB-D alignment smoke test."""

from __future__ import annotations

import os


os.environ["PHASE883_VARIANT"] = "sparse_wide20"
import run_phase883_rlbench_slide_fixed_variants as base  # noqa: E402


VARIANT = os.environ.get("PHASE885_VARIANT", "median").strip().lower()
REFERENCES = {"median": None, "ref3": 3, "ref9": 9, "ref13": 13}
if VARIANT not in REFERENCES:
    raise ValueError(f"unknown PHASE885_VARIANT={VARIANT!r}")

runner = base.runner
runner.SEEDS = (730074,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-broad-handle-route-indices",
        "9",
        "--trajectory-route-slide-global-fallback-max-shift",
        "0.10",
    ]
    reference = REFERENCES[VARIANT]
    if reference is not None:
        command += [
            "--trajectory-route-slide-broad-handle-grasp-reference-index",
            str(reference),
        ]
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase885-slide-route9-{VARIANT}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase885_route9_broad_alignment": {
        "variant": VARIANT,
        "route_index": 9,
        "grasp_reference_index": REFERENCES[VARIANT],
        "paired_fixed_state_seed": 730074,
        "maximum_train_episode_index": 63,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
