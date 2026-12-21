#!/usr/bin/env python3
"""Single fixed-state probe of the fourth-ranked Slide training route."""

from __future__ import annotations

import run_phase989_rlbench_slide52_rank2_probe as base


runner = base.runner
parent_policy_command = base.parent_policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + ["--trajectory-route-rank", "3"]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1000-slide52-rank3-probe.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1000_slide52_rank3_probe": {
        "task": base.TASK, "seed": 730079, "retrieval_rank": 3,
        "shared_body_frozen": True, "policy_privileged_state_used": False,
        "official_validation_data_used": False, "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
