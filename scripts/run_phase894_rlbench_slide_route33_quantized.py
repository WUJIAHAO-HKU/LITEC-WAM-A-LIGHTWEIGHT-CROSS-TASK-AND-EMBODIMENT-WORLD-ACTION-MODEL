#!/usr/bin/env python3
"""Fixed-state route-33 alignment quantization robustness test."""

from __future__ import annotations

import os


os.environ["PHASE883_VARIANT"] = "sparse_wide20"
import run_phase883_rlbench_slide_fixed_variants as base  # noqa: E402


LABEL = os.environ.get("PHASE894_QUANTIZATION", "q4").strip().lower()
QUANTA = {"q3": 0.003, "q4": 0.004}
if LABEL not in QUANTA:
    raise ValueError(f"unknown PHASE894_QUANTIZATION={LABEL!r}")

runner = base.runner
runner.SEEDS = (730078,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-slide-alignment-quantize-route-indices",
        "33",
        "--trajectory-route-slide-alignment-quantization",
        str(QUANTA[LABEL]),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = f"sparseroute-wam.rlbench-phase894-slide-route33-{LABEL}.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase894_route33_alignment_quantization": {
        "route_index": 33,
        "quantization_m": QUANTA[LABEL],
        "paired_fixed_state_seed": 730078,
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
