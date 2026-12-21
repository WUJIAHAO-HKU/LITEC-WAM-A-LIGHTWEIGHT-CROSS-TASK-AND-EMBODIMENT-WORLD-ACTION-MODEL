#!/usr/bin/env python3
"""Protocol-safe screen: keypoint Plug champion plus observation-only insertion search."""

from __future__ import annotations

import run_phase1262_rlbench_plug_champion_final_pose_keypoint_selection as base


runner = base.runner
runner.SEEDS = (730064,)
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    return parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-insertion-search",
    ]


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1281-plug-keypoint-search-seed64.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1281_plug_keypoint_observation_search_screen": {
        "episode_indices": [64, 64],
        "maximum_train_episode_index": 63,
        "parent_candidate": "phase1262 final-pose keypoint selection champion",
        "trigger": "policy-visible pose residual or continued rollout after release",
        "candidate_offsets_m": [0.0025, 0.005],
        "candidate_yaws_rad": [-0.035, 0.035],
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
        "used_for_parameter_selection": True,
    },
}


if __name__ == "__main__":
    runner.main()
