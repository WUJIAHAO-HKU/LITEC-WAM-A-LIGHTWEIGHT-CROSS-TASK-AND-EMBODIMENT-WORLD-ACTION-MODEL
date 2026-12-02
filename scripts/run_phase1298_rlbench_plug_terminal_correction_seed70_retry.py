#!/usr/bin/env python3
"""Single clean retry for phase1297 environment-timeout seed70."""

from __future__ import annotations

import run_phase1295_rlbench_plug_terminal_correction_seed66 as base


runner = base.runner
runner.SEEDS = (730070,)
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1298-plug-terminal-correction-seed70-retry.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1298_environment_timeout_retry": {
        "episode_indices": [70, 70],
        "phase1297_error": "EnvironmentStepTimeoutError",
        "retry_reason": "replace infrastructure error with one valid paired outcome",
        "maximum_train_episode_index": 63,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
