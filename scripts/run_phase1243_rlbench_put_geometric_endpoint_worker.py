#!/usr/bin/env python3
"""One closed-loop PutUmbrella screen with the sparse geometric endpoint head."""

from __future__ import annotations

import os
from pathlib import Path

import run_phase918_rlbench_put_endpoint_rank0_paired8 as base


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
ARTIFACT = Path(os.environ.get(
    "EIWAM_PUT_ARTIFACT",
    str(ROOT / "results/phase1242_rlbench_put_geometric_endpoint/put_geometric_endpoint_adapter.npz"),
))
SEED = int(os.environ["EIWAM_PUT_SEED"])
LABEL = os.environ.get("EIWAM_PUT_LABEL", "geometric_endpoint")

runner = base.runner
parent_policy_command = base.runner.policy_command


def policy_command(adapter: Path, port: int) -> list[str]:
    command = list(parent_policy_command(adapter, port))
    option = "--trajectory-route-put-endpoint-adapter"
    while option in command:
        index = command.index(option)
        del command[index:index + 2]
    while "--trajectory-route-put-endpoint-rank0-only" in command:
        command.remove("--trajectory-route-put-endpoint-rank0-only")
    while "--trajectory-route-put-body-route-alignment" in command:
        command.remove("--trajectory-route-put-body-route-alignment")
    grasp_comp = "--trajectory-route-put-grasp-transform-compensation"
    if os.environ.get("EIWAM_PUT_DISABLE_GRASP_COMP", "0") == "1":
        while grasp_comp in command:
            index = command.index(grasp_comp)
            del command[index:index + 4]
    preclose = "--trajectory-route-put-preclose-reach-gate"
    if os.environ.get("EIWAM_PUT_REMOVE_PRECLOSE", "0") == "1":
        while preclose in command:
            index = command.index(preclose)
            del command[index:index + 2]
    command += [
        option,
        str(ARTIFACT),
        "--trajectory-route-put-body-attachment-retry",
        "--trajectory-route-put-wrist-carry-servo",
        "--trajectory-route-put-contact-insertion-search",
        "--trajectory-route-put-post-release-retry",
    ]
    route_rank = os.environ.get("EIWAM_PUT_ROUTE_RANK")
    if route_rank is not None:
        command += ["--trajectory-route-rank", route_rank]
    if os.environ.get("EIWAM_PUT_OVERHEAD", "0") == "1":
        command.append("--trajectory-route-put-endpoint-overhead-approach")
    return command


runner.policy_command = policy_command
runner.SEEDS = (SEED,)
runner.OUT = ROOT / "results/phase1243_rlbench_put_geometric_endpoint_screen" / LABEL / f"seed{SEED}"
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase1243-put-geometric-endpoint-worker.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1243_put_geometric_endpoint": {
        "selection_seed": SEED,
        "artifact": str(ARTIFACT),
        "fit_episode_indices": [0, 55],
        "holdout_episode_indices": [56, 63],
        "selection_episode_indices": [64, 71],
        "rank_gate": False,
        "body_route_alignment": False,
        "preclose_reach_gate": (
            os.environ.get("EIWAM_PUT_REMOVE_PRECLOSE", "0") != "1"
        ),
        "grasp_yaw_alignment": False,
        "body_attachment_retry": True,
        "wrist_carry_servo": True,
        "contact_insertion_search": True,
        "post_release_observation_retry": True,
        "grasp_transform_compensation": (
            "disabled"
            if os.environ.get("EIWAM_PUT_DISABLE_GRASP_COMP", "0") == "1"
            else "parent"
        ),
        "overhead_approach": os.environ.get("EIWAM_PUT_OVERHEAD", "0") == "1",
        "route_rank": (
            None
            if os.environ.get("EIWAM_PUT_ROUTE_RANK") is None
            else int(os.environ["EIWAM_PUT_ROUTE_RANK"])
        ),
        "shared_body_frozen": True,
        "policy_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    if not ARTIFACT.exists():
        raise FileNotFoundError(ARTIFACT)
    runner.main()
