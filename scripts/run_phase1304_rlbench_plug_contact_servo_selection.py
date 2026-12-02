#!/usr/bin/env python3
"""Paired train-held-out selection gate for the learned Plug contact servo.

The candidate keeps the accepted frozen EI-WAM policy intact and enables one
train-only RGB-D contact expert only for the terminal insertion phase.  The
variant is selected through PHASE1304_CONTACT_VARIANT so success-only and
mixed-supervision checkpoints can be compared under identical seeds.
"""

from __future__ import annotations

import os

import run_phase1297_rlbench_plug_terminal_correction_selection as base


runner = base.runner
runner.SEEDS = tuple(range(730064, 730072))

VARIANT = os.environ.get("PHASE1304_CONTACT_VARIANT", "mixed").strip().lower()
CHECKPOINTS = {
    "success_only": (
        "/root/blockdata1/eiwam_rlbench_results/"
        "phase1302_rlbench_plug_contact_servo_full/plug_contact_servo.pt"
    ),
    "mixed": (
        "/root/blockdata1/eiwam_rlbench_results/"
        "phase1303_rlbench_plug_contact_servo_all_contacts/plug_contact_servo.pt"
    ),
}
if VARIANT not in CHECKPOINTS:
    raise ValueError(
        f"unsupported PHASE1304_CONTACT_VARIANT={VARIANT!r}; "
        f"choose one of {sorted(CHECKPOINTS)}"
    )
CONTACT_SERVO = CHECKPOINTS[VARIANT]
CONTACT_SERVO = os.environ.get(
    "PHASE1304_CONTACT_CHECKPOINT", CONTACT_SERVO
).strip()
CONTACT_GATE = os.environ.get("PHASE1304_CONTACT_GATE_CHECKPOINT", "").strip()
RELEASE_GATE = os.environ.get("PHASE1304_RELEASE_GATE_CHECKPOINT", "").strip()
SPATIAL_GEOMETRY = os.environ.get(
    "PHASE1304_SPATIAL_GEOMETRY_CHECKPOINT", ""
).strip()
POST_CONTACT_SPATIAL_GEOMETRY = os.environ.get(
    "PHASE1304_POST_CONTACT_SPATIAL_GEOMETRY_CHECKPOINT", ""
).strip()
MAX_STEP_M = float(os.environ.get("PHASE1304_MAX_STEP_M", "0.006"))
MAX_ROTATION_RAD = float(os.environ.get("PHASE1304_MAX_ROTATION_RAD", "0.0"))
ROTATION_DEADBAND_RAD = float(
    os.environ.get("PHASE1304_ROTATION_DEADBAND_RAD", "0.0")
)
MAX_TOTAL_M = float(os.environ.get("PHASE1304_MAX_TOTAL_M", "0.012"))
CONTACT_THRESHOLD = float(os.environ.get("PHASE1304_CONTACT_THRESHOLD", "0.55"))
RELEASE_THRESHOLD = float(
    os.environ.get("PHASE1304_RELEASE_THRESHOLD", "-1.0")
)
MAX_STEPS = int(os.environ.get("PHASE1304_MAX_STEPS", "12"))
GEOMETRY_WEIGHT = float(os.environ.get("PHASE1304_GEOMETRY_WEIGHT", "0.0"))
POST_CONTACT_GEOMETRY_WEIGHT = float(
    os.environ.get("PHASE1304_POST_CONTACT_GEOMETRY_WEIGHT", "-1.0")
)
TRANSLATION_ROTATION_GATE_RAD = float(
    os.environ.get("PHASE1304_TRANSLATION_ROTATION_GATE_RAD", "0.0")
)
ALTERNATE_VARIANT = os.environ.get("PHASE1304_ALTERNATE_VARIANT", "").strip().lower()
ALTERNATE_CHECKPOINT = CHECKPOINTS.get(ALTERNATE_VARIANT)
ALTERNATE_MAX_RETRIEVAL_DISTANCE = float(
    os.environ.get("PHASE1304_ALTERNATE_MAX_RETRIEVAL_DISTANCE", "-1.0")
)
RELEASE_GEOMETRY_MIN_M = float(
    os.environ.get("PHASE1304_RELEASE_GEOMETRY_MIN_M", "0.0")
)
RELEASE_GEOMETRY_MAX_M = float(
    os.environ.get("PHASE1304_RELEASE_GEOMETRY_MAX_M", "0.0")
)
CONTACT_CONFIRM_STEPS = int(
    os.environ.get("PHASE1304_CONTACT_CONFIRM_STEPS", "1")
)
POST_CONTACT_MIN_STEPS = int(
    os.environ.get("PHASE1304_POST_CONTACT_MIN_STEPS", "0")
)
POST_CONTACT_AXIAL_STEP_M = float(
    os.environ.get("PHASE1304_POST_CONTACT_AXIAL_STEP_M", "0.0")
)
POST_CONTACT_AXIAL_BUDGET_M = float(
    os.environ.get("PHASE1304_POST_CONTACT_AXIAL_BUDGET_M", "0.0")
)
POST_CONTACT_DIRECTION_M = tuple(float(value) for value in os.environ.get(
    "PHASE1304_POST_CONTACT_DIRECTION_M", "0.0,0.0,0.0"
).split(","))
if len(POST_CONTACT_DIRECTION_M) != 3:
    raise ValueError(
        "PHASE1304_POST_CONTACT_DIRECTION_M must contain three comma-separated values"
    )
POST_CONTACT_LATCHED_GEOMETRY = os.environ.get(
    "PHASE1304_POST_CONTACT_LATCHED_GEOMETRY", "0"
).strip().lower() in {"1", "true", "yes", "on"}
GEOMETRY_TARGET_M = tuple(float(value) for value in os.environ.get(
    "PHASE1304_GEOMETRY_TARGET_M", "0.0,0.0,0.0"
).split(","))
if len(GEOMETRY_TARGET_M) != 3:
    raise ValueError("PHASE1304_GEOMETRY_TARGET_M must contain three comma-separated values")
RELEASE_PROTOTYPE_MAX_ERROR_M = float(
    os.environ.get("PHASE1304_RELEASE_PROTOTYPE_MAX_ERROR_M", "0.0")
)
RELEASE_MOTION_MAX_M = float(
    os.environ.get("PHASE1304_RELEASE_MOTION_MAX_M", "0.0")
)
RELEASE_ROTATION_MAX_RAD = float(
    os.environ.get("PHASE1304_RELEASE_ROTATION_MAX_RAD", "0.0")
)
RELEASE_RELIEF_M = float(
    os.environ.get("PHASE1304_RELEASE_RELIEF_M", "0.0")
)
RELEASE_ADVANCE_M = float(
    os.environ.get("PHASE1304_RELEASE_ADVANCE_M", "0.0")
)
PROJECT_MOTION_TO_ENDPOINT_AXIS = os.environ.get(
    "PHASE1304_PROJECT_MOTION_TO_ENDPOINT_AXIS", "0"
).strip().lower() in {"1", "true", "yes", "on"}
PROJECT_MOTION_TO_ROUTE_AXIS = os.environ.get(
    "PHASE1304_PROJECT_MOTION_TO_ROUTE_AXIS", "0"
).strip().lower() in {"1", "true", "yes", "on"}
REQUIRE_CONTACT_ACQUISITION = os.environ.get(
    "PHASE1304_REQUIRE_CONTACT_ACQUISITION", "0"
).strip().lower() in {"1", "true", "yes", "on"}
RELEASE_ON_CONFIRM = os.environ.get(
    "PHASE1304_RELEASE_ON_CONFIRM", "0"
).strip().lower() in {"1", "true", "yes", "on"}
RELEASE_ON_GEOMETRY_ONLY = os.environ.get(
    "PHASE1304_RELEASE_ON_GEOMETRY_ONLY", "0"
).strip().lower() in {"1", "true", "yes", "on"}
SEED_TEXT = os.environ.get("PHASE1304_SEEDS", "").strip()
if SEED_TEXT:
    runner.SEEDS = tuple(int(value) for value in SEED_TEXT.split(","))
parent_policy_command = runner.policy_command


def policy_command(adapter, port):
    command = parent_policy_command(adapter, port) + [
        "--trajectory-route-plug-contact-servo", CONTACT_SERVO,
        "--trajectory-route-plug-contact-servo-max-step", str(MAX_STEP_M),
        "--trajectory-route-plug-contact-servo-max-rotation",
        str(MAX_ROTATION_RAD),
        "--trajectory-route-plug-contact-servo-rotation-deadband",
        str(ROTATION_DEADBAND_RAD),
        "--trajectory-route-plug-contact-servo-max-total", str(MAX_TOTAL_M),
        "--trajectory-route-plug-contact-servo-threshold", str(CONTACT_THRESHOLD),
        "--trajectory-route-plug-contact-servo-max-steps", str(MAX_STEPS),
        "--trajectory-route-plug-contact-servo-geometry-weight", str(GEOMETRY_WEIGHT),
        "--trajectory-route-plug-contact-servo-post-contact-geometry-weight",
        str(POST_CONTACT_GEOMETRY_WEIGHT),
        "--trajectory-route-plug-contact-servo-translation-rotation-gate",
        str(TRANSLATION_ROTATION_GATE_RAD),
        "--trajectory-route-plug-contact-servo-release-geometry-min",
        str(RELEASE_GEOMETRY_MIN_M),
        "--trajectory-route-plug-contact-servo-release-geometry-max",
        str(RELEASE_GEOMETRY_MAX_M),
        "--trajectory-route-plug-contact-servo-contact-confirm-steps",
        str(CONTACT_CONFIRM_STEPS),
        "--trajectory-route-plug-contact-servo-post-contact-min-steps",
        str(POST_CONTACT_MIN_STEPS),
        "--trajectory-route-plug-contact-servo-post-contact-axial-step",
        str(POST_CONTACT_AXIAL_STEP_M),
        "--trajectory-route-plug-contact-servo-post-contact-axial-budget",
        str(POST_CONTACT_AXIAL_BUDGET_M),
        "--trajectory-route-plug-contact-servo-post-contact-direction",
        *(str(value) for value in POST_CONTACT_DIRECTION_M),
        "--trajectory-route-plug-contact-servo-geometry-target",
        *(str(value) for value in GEOMETRY_TARGET_M),
        "--trajectory-route-plug-contact-servo-release-prototype-max-error",
        str(RELEASE_PROTOTYPE_MAX_ERROR_M),
        "--trajectory-route-plug-contact-servo-release-motion-max",
        str(RELEASE_MOTION_MAX_M),
        "--trajectory-route-plug-contact-servo-release-rotation-max",
        str(RELEASE_ROTATION_MAX_RAD),
        "--trajectory-route-plug-contact-servo-release-relief",
        str(RELEASE_RELIEF_M),
        "--trajectory-route-plug-contact-servo-release-advance",
        str(RELEASE_ADVANCE_M),
    ]
    if CONTACT_GATE:
        command += [
            "--trajectory-route-plug-contact-servo-gate", CONTACT_GATE,
        ]
    if RELEASE_GATE:
        command += [
            "--trajectory-route-plug-contact-servo-release-gate", RELEASE_GATE,
            "--trajectory-route-plug-contact-servo-release-threshold",
            str(RELEASE_THRESHOLD),
        ]
    if SPATIAL_GEOMETRY:
        command += [
            "--trajectory-route-plug-spatial-geometry", SPATIAL_GEOMETRY,
        ]
    if POST_CONTACT_SPATIAL_GEOMETRY:
        command += [
            "--trajectory-route-plug-post-contact-spatial-geometry",
            POST_CONTACT_SPATIAL_GEOMETRY,
        ]
    if ALTERNATE_CHECKPOINT is not None:
        command += [
            "--trajectory-route-plug-contact-servo-alternate",
            ALTERNATE_CHECKPOINT,
            "--trajectory-route-plug-contact-servo-alternate-max-retrieval-distance",
            str(ALTERNATE_MAX_RETRIEVAL_DISTANCE),
        ]
    if RELEASE_ON_CONFIRM:
        command.append(
            "--trajectory-route-plug-contact-servo-release-on-confirm"
        )
    if RELEASE_ON_GEOMETRY_ONLY:
        command.append(
            "--trajectory-route-plug-contact-servo-release-on-geometry-only"
        )
    if PROJECT_MOTION_TO_ENDPOINT_AXIS:
        command.append(
            "--trajectory-route-plug-contact-servo-project-motion-to-endpoint-axis"
        )
    if PROJECT_MOTION_TO_ROUTE_AXIS:
        command.append(
            "--trajectory-route-plug-contact-servo-project-motion-to-route-axis"
        )
    if REQUIRE_CONTACT_ACQUISITION:
        command.append(
            "--trajectory-route-plug-contact-servo-require-contact-acquisition"
        )
    if POST_CONTACT_LATCHED_GEOMETRY:
        command.append(
            "--trajectory-route-plug-contact-servo-post-contact-latched-geometry"
        )
    return command


runner.policy_command = policy_command
runner.SUMMARY_SCHEMA = (
    "sparseroute-wam.rlbench-phase1304-plug-contact-servo-selection.v1"
)
runner.POLICY_METADATA_EXTRA = {
    **runner.POLICY_METADATA_EXTRA,
    "phase1304_learned_contact_servo_selection": {
        "variant": VARIANT,
        "checkpoint": CONTACT_SERVO,
        "contact_gate_checkpoint": CONTACT_GATE or None,
        "release_gate_checkpoint": RELEASE_GATE or None,
        "spatial_geometry_checkpoint": SPATIAL_GEOMETRY or None,
        "post_contact_spatial_geometry_checkpoint": (
            POST_CONTACT_SPATIAL_GEOMETRY or None
        ),
        "max_step_m": MAX_STEP_M,
        "max_rotation_rad": MAX_ROTATION_RAD,
        "rotation_deadband_rad": ROTATION_DEADBAND_RAD,
        "max_total_m": MAX_TOTAL_M,
        "contact_threshold": CONTACT_THRESHOLD,
        "release_threshold": RELEASE_THRESHOLD,
        "max_steps": MAX_STEPS,
        "geometry_weight": GEOMETRY_WEIGHT,
        "post_contact_geometry_weight": POST_CONTACT_GEOMETRY_WEIGHT,
        "translation_rotation_gate_rad": TRANSLATION_ROTATION_GATE_RAD,
        "alternate_variant": ALTERNATE_VARIANT or None,
        "alternate_checkpoint": ALTERNATE_CHECKPOINT,
        "alternate_max_retrieval_distance": ALTERNATE_MAX_RETRIEVAL_DISTANCE,
        "release_geometry_min_m": RELEASE_GEOMETRY_MIN_M,
        "release_geometry_max_m": RELEASE_GEOMETRY_MAX_M,
        "contact_confirm_steps": CONTACT_CONFIRM_STEPS,
        "post_contact_min_steps": POST_CONTACT_MIN_STEPS,
        "post_contact_axial_step_m": POST_CONTACT_AXIAL_STEP_M,
        "post_contact_axial_budget_m": POST_CONTACT_AXIAL_BUDGET_M,
        "post_contact_direction_m": list(POST_CONTACT_DIRECTION_M),
        "post_contact_latched_geometry": POST_CONTACT_LATCHED_GEOMETRY,
        "geometry_target_m": list(GEOMETRY_TARGET_M),
        "release_prototype_max_error_m": RELEASE_PROTOTYPE_MAX_ERROR_M,
        "release_motion_max_m": RELEASE_MOTION_MAX_M,
        "release_rotation_max_rad": RELEASE_ROTATION_MAX_RAD,
        "release_relief_m": RELEASE_RELIEF_M,
        "release_advance_m": RELEASE_ADVANCE_M,
        "project_motion_to_endpoint_axis": PROJECT_MOTION_TO_ENDPOINT_AXIS,
        "project_motion_to_route_axis": PROJECT_MOTION_TO_ROUTE_AXIS,
        "require_contact_acquisition": REQUIRE_CONTACT_ACQUISITION,
        "release_on_confirm": RELEASE_ON_CONFIRM,
        "release_on_geometry_only": RELEASE_ON_GEOMETRY_ONLY,
        "episode_indices": [64, 71],
        "paired_baseline": (
            "/root/blockdata1/eiwam_rlbench_results/"
            "phase1297_rlbench_plug_terminal_correction_selection/summary.json"
        ),
        "baseline_successes": 2,
        "baseline_trials": 8,
        "maximum_training_episode_index": 63,
        "runtime_inputs": ["front_rgbd", "wrist_rgbd", "ee_pose"],
        "shared_body_frozen": True,
        "embodiment_adapter_frozen": True,
        "simulator_privileged_state_used": False,
        "official_validation_data_used": False,
        "sealed_test_data_used": False,
    },
}


if __name__ == "__main__":
    runner.main()
