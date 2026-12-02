#!/usr/bin/env python3
"""Full MT15 regression with task-isolated, selection-approved routes."""

from __future__ import annotations

import json
from pathlib import Path

import run_phase815_rlbench_strict_composite_v23_closemicrowave_top5 as base


ROOT = Path(__file__).resolve().parents[1]
PUT_DECISION = (
    ROOT / "results/phase824_rlbench_put_geometry_knn_selection/decision.json"
)
PLUG_DECISION = ROOT / "results/phase821_rlbench_plug_margin_selection/decision.json"
PHASE803_DECISION = ROOT / "results/phase803_rlbench_put_statebank/decision.json"
PUT_ENDPOINT_ADAPTER = (
    ROOT / "results/phase802_rlbench_put_endpoint_adapter/put_endpoint_adapter.npz"
)


def load_selection(path: Path, schema: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != schema:
        raise RuntimeError(f"unexpected selection schema in {path}: {payload.get('schema')}")
    if payload.get("selection_episode_indices") != [64, 71]:
        raise RuntimeError(f"selection split violation in {path}")
    if payload.get("official_validation_used") or payload.get("sealed_test_used"):
        raise RuntimeError(f"validation/test leakage recorded in {path}")
    if payload.get("trials") != 8:
        raise RuntimeError(f"incomplete selection evidence in {path}")
    return payload


put_decision = load_selection(
    PUT_DECISION, "sparseroute-wam.rlbench-phase824-put-geometry-knn-selection.v1"
)
plug_decision = load_selection(
    PLUG_DECISION, "sparseroute-wam.rlbench-phase821-plug-margin-selection.v1"
)
phase803_decision = json.loads(PHASE803_DECISION.read_text(encoding="utf-8"))
if (
    phase803_decision.get("schema")
    != "sparseroute-wam.rlbench-phase803-put-statebank-decision.v1"
    or not phase803_decision.get("accepted")
    or phase803_decision.get("maximum_train_route_episode_index") != 63
    or phase803_decision.get("official_validation_used")
    or phase803_decision.get("sealed_test_used")
):
    raise RuntimeError("phase803 Put endpoint evidence is not protocol-safe")
if not PUT_ENDPOINT_ADAPTER.is_file():
    raise FileNotFoundError(PUT_ENDPOINT_ADAPTER)

PUT_KNN_ACCEPTED = bool(put_decision["accepted"])
PLUG_ACCEPTED = bool(plug_decision["accepted"])


runner = base.runner
parent_policy_command = base.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port)
    alignment_flag = "--trajectory-route-umbrella-grasp-alignment-tasks"
    alignment_index = command.index(alignment_flag)
    alignment_end = alignment_index + 1
    while alignment_end < len(command) and not command[alignment_end].startswith("--"):
        alignment_end += 1
    command[alignment_index + 1 : alignment_end] = [
        "take_umbrella_out_of_umbrella_stand",
        "put_umbrella_in_umbrella_stand",
    ]
    command += [
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815", "-0.028306", "-0.073352",
        "--trajectory-route-put-preclose-reach-gate", "0.015",
        "--trajectory-route-put-release-visual-alignment",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-visual-insertion-depth", "0.012",
        "--trajectory-route-put-release-route-handle-geometry",
        "--trajectory-route-put-release-position-tolerance", "0.001",
        "--trajectory-route-put-direct-tip-alignment",
        "--trajectory-route-put-body-route-alignment",
        "--trajectory-route-put-body-rank1-translation-threshold", "0.06",
        "--trajectory-route-put-body-rank2-axis-threshold", "0.01",
        "--trajectory-route-put-body-rank2-translation-threshold", "0.06",
        "--trajectory-route-put-post-release-retry",
        "--trajectory-route-put-grasp-yaw-alignment",
        "--trajectory-route-put-body-attachment-retry",
        "--trajectory-route-put-endpoint-adapter", str(PUT_ENDPOINT_ADAPTER),
    ]
    if PLUG_ACCEPTED:
        command += [
            "--trajectory-route-plug-terminal-extension",
            "0.002",
        ]
    # Global contact dwells deadlock gripperless CloseMicrowave routes.  Put
    # already activates identical dwell semantics locally through its positive
    # pre-close reach gate, so the global switch must never enter this command.
    if "--trajectory-route-contact-dwells" in command:
        raise RuntimeError("global contact dwell escaped the Put task boundary")
    if "--trajectory-route-put-preclose-reach-gate" not in command:
        raise RuntimeError("Put-local contact dwell activation is missing")
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase829-strict-composite-v26-taskisolated.v1"
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "task_specific_corrections_enabled": True,
    "hand_authored_servo_enabled": True,
    "shared_adapter_frozen": True,
    "phase829_selection_approved_task_local_routes": {
        "phase803_put_endpoint_stack_accepted": True,
        "phase803_put_decision": str(PHASE803_DECISION.relative_to(ROOT)),
        "phase803_put_candidate_successes": phase803_decision["candidate_successes"],
        "phase803_put_new_success_seeds": phase803_decision["new_success_seeds"],
        "phase803_put_endpoint_adapter": str(PUT_ENDPOINT_ADAPTER.relative_to(ROOT)),
        "phase803_put_endpoint_adapter_parameters": 216,
        "global_contact_dwells_enabled": False,
        "put_contact_dwell_via_preclose_gate": True,
        "close_microwave_regression_guard": [730072, 730073],
        "put_geometry_knn_selection_accepted_for_ablation": PUT_KNN_ACCEPTED,
        "put_geometry_knn_integrated": False,
        "put_geometry_knn_exclusion_reason": (
            "phase803 already passed the disjoint closed-loop gate; KNN was not "
            "paired against that accepted Put champion"
        ),
        "put_selection_decision": str(PUT_DECISION.relative_to(ROOT)),
        "put_selection_baseline_successes": put_decision["baseline_successes"],
        "put_selection_candidate_successes": put_decision["candidate_successes"],
        "plug_terminal_extension_2mm_accepted": PLUG_ACCEPTED,
        "plug_selection_decision": str(PLUG_DECISION.relative_to(ROOT)),
        "plug_selection_baseline_successes": plug_decision["baseline_successes"],
        "plug_selection_candidate_successes": plug_decision["candidate_successes"],
        "maximum_train_episode_index": 63,
        "selection_episode_indices": [64, 71],
        "closed_loop_gate_episode_indices": [72, 79],
        "shared_body_frozen": True,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
