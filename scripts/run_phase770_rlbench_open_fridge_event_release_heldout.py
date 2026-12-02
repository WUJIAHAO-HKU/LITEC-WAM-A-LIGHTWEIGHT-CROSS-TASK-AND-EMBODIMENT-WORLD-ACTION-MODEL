#!/usr/bin/env python3
"""Held-out gate for the selected event-aware gripper transition release."""

from __future__ import annotations

import json
import os
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
decision = json.loads((ROOT / "results/phase769_rlbench_open_fridge_event_release_calibration/decision.json").read_text())
if not decision["accepted"] or decision["selected"] is None:
    raise RuntimeError("Phase770 requires an accepted Phase769 candidate")
os.environ["PHASE769_AFTER"] = str(decision["selected"]["event_release_after"])
import run_phase769_rlbench_open_fridge_event_release_calibration as base


runner = base.runner
runner.SEEDS = tuple(range(730076, 730080))
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase770-open-fridge-event-release-heldout.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase769_observation_actuation_event_release": {
        **runner.POLICY_METADATA_EXTRA["phase769_observation_actuation_event_release"],
        "heldout_development_used": True,
        "heldout_episode_indices": [76, 79],
    },
}


if __name__ == "__main__":
    runner.main()
