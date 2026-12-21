#!/usr/bin/env python3
"""MT15 composite with the Phase558-confirmed slide variant."""

from __future__ import annotations

import json

import run_phase546_rlbench_strict_composite_gate_v2 as composite


runner = composite.runner
CONFIRMATION = (
    runner.ROOT
    / "results/phase558_rlbench_slide_combined_heldout/confirmation.json"
)
result = json.loads(CONFIRMATION.read_text())
if not result.get("accepted") or not result.get("accepted_variant"):
    raise RuntimeError("Phase559 requires an accepted Phase558 slide variant")
VARIANT = str(result["accepted_variant"])
VARIANT_FLAGS = {
    "wide_observed_pull": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-observed-pull-completion",
    ),
    "wide_extend20": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-pull-extension", "0.020",
    ),
    "wide_observed_extend20": (
        "--trajectory-route-contact-dwells",
        "--trajectory-route-slide-handle-alignment",
        "--trajectory-route-slide-global-fallback-max-shift", "0.08",
        "--trajectory-route-slide-preclose-reach-gate", "0.015",
        "--trajectory-route-slide-observed-pull-completion",
        "--trajectory-route-slide-pull-extension", "0.020",
    ),
}
if VARIANT not in VARIANT_FLAGS:
    raise RuntimeError(f"unsupported accepted Phase558 variant: {VARIANT}")
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    command += list(VARIANT_FLAGS[VARIANT])
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase559-strict-composite-v3.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "slide_phase558_variant": VARIANT,
    "slide_phase558_confirmation": str(CONFIRMATION),
    "slide_phase558_accepted": True,
}


if __name__ == "__main__":
    runner.main()
