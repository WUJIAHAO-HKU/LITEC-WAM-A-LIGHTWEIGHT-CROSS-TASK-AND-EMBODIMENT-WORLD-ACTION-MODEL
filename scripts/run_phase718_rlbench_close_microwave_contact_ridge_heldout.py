#!/usr/bin/env python3
"""Heldout-development confirmation for accepted CloseMicrowave RGB-D alignment."""

from __future__ import annotations

import run_phase717_rlbench_close_microwave_contact_ridge_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase718-close-microwave-contact-ridge-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "close_microwave_contact_ridge": {
        **runner.POLICY_METADATA_EXTRA["close_microwave_contact_ridge"],
        "heldout_development_episode_indices": [76, 79],
        "heldout_development_used": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
