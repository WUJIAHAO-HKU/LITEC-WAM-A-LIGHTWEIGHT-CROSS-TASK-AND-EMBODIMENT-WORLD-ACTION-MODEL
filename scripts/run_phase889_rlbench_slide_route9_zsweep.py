#!/usr/bin/env python3
"""Fixed-state SlideCabinet route-9 vertical alignment sweep."""

from __future__ import annotations

import os


os.environ["PHASE883_VARIANT"] = "sparse_wide20"
import run_phase883_rlbench_slide_fixed_variants as base  # noqa: E402


Z_LABEL = os.environ.get("PHASE889_Z_LABEL", "z0").strip().lower()
Z_CORRECTIONS = {"z0": 0.0, "z5": 0.005, "z10": 0.010}
if Z_LABEL not in Z_CORRECTIONS:
    raise ValueError(f"unknown PHASE889_Z_LABEL={Z_LABEL!r}")

runner = base.runner
runner.SEEDS = (730074,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-global-fallback-max-shift",
        "0.10",
        "--trajectory-route-slide-wide-alignment-z-correction",
        str(Z_CORRECTIONS[Z_LABEL]),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase889-slide-route9-{Z_LABEL}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase889_route9_vertical_alignment": {
        "route_index": 9,
        "vertical_correction_m": Z_CORRECTIONS[Z_LABEL],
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
