#!/usr/bin/env python3
"""Full MT15 replay with accepted event-aware gripper-transition release."""

from __future__ import annotations

import json

import run_phase714_rlbench_strict_composite_v22 as base


ROOT = base.runner.ROOT
decision = json.loads((ROOT / "results/phase771_rlbench_open_fridge_event_release_selection/decision.json").read_text())
if not decision["accepted"]:
    raise RuntimeError("Phase772 requires an accepted Phase771 decision")
TASK = "open_fridge"
AFTER = int(decision["event_release_after"])
runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    deployed = str(ROOT / "scripts/run_eiwam_rlbench.py")
    candidate = str(ROOT / "scripts/run_eiwam_rlbench_phase769_candidate.py")
    command[command.index(deployed)] = candidate
    return command + [
        "--trajectory-route-observation-progress-event-release-tasks", TASK,
        "--trajectory-route-observation-progress-event-release-after", str(AFTER),
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase772-strict-composite-v25.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase772_event_aware_progress_routing": {
        "decision": "results/phase771_rlbench_open_fridge_event_release_selection/decision.json",
        "task": TASK,
        "event_release_after": AFTER,
        "minimum_net_new_development_successes": 2,
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
