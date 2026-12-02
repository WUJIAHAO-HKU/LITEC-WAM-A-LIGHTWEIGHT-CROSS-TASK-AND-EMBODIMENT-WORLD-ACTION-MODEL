#!/usr/bin/env python3
"""Serve an EI-WAM RLBench adapter through the benchmark TCP contract."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sparseroute_wam.data import RLBenchNormalizer
from sparseroute_wam.models import (
    RLBenchContactRecoveryAdapter,
    RLBenchIsolatedSparseRouteWAM,
)
from sparseroute_wam.models.rlbench_keypose_route import (
    RLBenchKeyposeRoute,
    RLBenchObservationProgress,
    RLBenchPointRoute,
    RLBenchSpatialKeyposeRoute,
    advance_observation_progress,
    build_point_route_features,
    split_macro_action,
)
from sparseroute_wam.models.rlbench_trajectory_route import (
    RLBenchTrajectoryRoute,
    quaternion_angle_xyzw,
    quaternion_multiply_xyzw,
    red_reach_target_centroid,
)
from sparseroute_wam.models.put_dualview_delta_expert import (
    PUT_TASK,
    PutDualViewDeltaRuntime,
    build_transformed_route_action_chunk,
)
from sparseroute_wam.models.put_route_relative_residual_expert import (
    PutRouteRelativeResidualRuntime,
)
from sparseroute_wam.models.put_carry_endpoint_expert import (
    PutCarryEndpointRuntime,
)
from sparseroute_wam.models.put_carry_pose_expert import PutCarryPoseRuntime
from sparseroute_wam.models.open_fridge_grasp_ridge import OpenFridgeGraspRidge
from sparseroute_wam.models.toilet_grasp_ridge import ToiletGraspRidge
from train_eiwam_arx5 import build_backbone, file_sha256, load_torch
from train_rlbench_contact_heatmap_probe import (
    ContactHeatmap, expected_pixel, unproject_at_height,
)
from train_rlbench_contact_goal_adapter import (
    ContactGoalAdapter, adapter_features,
)
from train_rlbench_wrist_contact_gate import WristContactGate, local_peak_pixel


def quaternion_from_rotvec_xyzw(rotvec: np.ndarray) -> np.ndarray:
    """Convert an axis-angle rotation vector to a normalized XYZW quaternion."""
    value = np.asarray(rotvec, np.float32).reshape(3)
    angle = float(np.linalg.norm(value))
    if angle < 1e-8:
        return np.asarray([0.0, 0.0, 0.0, 1.0], np.float32)
    axis = value / angle
    half = 0.5 * angle
    return np.concatenate((axis * np.sin(half), [np.cos(half)])).astype(np.float32)


def recover_finite_ee_pose(
    value: object, previous: np.ndarray | None
) -> tuple[np.ndarray, bool]:
    """Return a usable xyz+xyzw pose, latching one transient invalid frame.

    CoppeliaSim can emit a non-finite pose immediately after an IK/path-planning
    failure.  Feeding it into the action adapter aborts the policy request and
    therefore the whole rollout.  Reusing the last observed finite pose lets
    the existing safe-action/recovery path issue one valid command instead.
    """
    pose = np.asarray(value, dtype=np.float32).reshape(-1)
    if pose.size < 7:
        raise ValueError("RLBench act message requires a seven-dimensional EE pose")
    pose = pose[:7]
    if np.all(np.isfinite(pose)):
        return pose.copy(), False
    if previous is None:
        raise ValueError("first RLBench EE pose must contain seven finite values")
    fallback = np.asarray(previous, dtype=np.float32).reshape(-1)
    if fallback.size != 7 or not np.all(np.isfinite(fallback)):
        raise ValueError("previous RLBench EE pose must contain seven finite values")
    return fallback.copy(), True


def recover_finite_latent_action(
    value: object, gripper: float
) -> tuple[np.ndarray, bool]:
    """Replace one numerically invalid latent command with a Cartesian hold."""
    latent = np.asarray(value, dtype=np.float32).reshape(-1)
    if latent.size != 7:
        raise ValueError("RLBench latent action must contain seven values")
    if np.all(np.isfinite(latent)):
        return latent.copy(), False
    hold = np.zeros(7, dtype=np.float32)
    hold[6] = float(gripper)
    return hold, True


def learned_contact_recovery_features(
    route_progress: float,
    nominal_latent: np.ndarray,
    current_gripper: float,
    target_gripper: float,
    route_deviation_m: float,
) -> np.ndarray:
    """Build the six observable features used by the recovery adapter."""
    nominal = np.asarray(nominal_latent, dtype=np.float32).reshape(7)
    return np.asarray(
        [
            float(np.clip(route_progress, 0.0, 1.0)),
            min(float(np.linalg.norm(nominal[:3])) / 0.10, 2.0),
            min(float(np.linalg.norm(nominal[3:6])) / 0.50, 2.0),
            float(current_gripper >= 0.5),
            float(target_gripper >= 0.5),
            min(max(float(route_deviation_m), 0.0) / 0.05, 2.0),
        ],
        dtype=np.float32,
    )


def resample_binary_gripper_sequence(
    logits: object, execution_horizon: int
) -> np.ndarray:
    """Align a learned gripper sequence with the routed execution horizon.

    PointRoute-v3 stores four gripper logits.  Some calibration routes divide
    the same learned macro pose over eight safe controller steps.  Nearest
    temporal resampling preserves both endpoints and the learned transition
    order without inventing labels or changing the pose prediction.
    """
    sequence = np.asarray(logits, dtype=np.float32).reshape(-1)
    horizon = int(execution_horizon)
    if sequence.size < 1:
        raise ValueError("PointRoute gripper sequence cannot be empty")
    if horizon < 1:
        raise ValueError("PointRoute execution horizon must be positive")
    binary = (
        1.0 / (1.0 + np.exp(-np.clip(sequence, -30.0, 30.0))) >= 0.5
    ).astype(np.float32)
    if binary.size == horizon:
        return binary
    indices = np.rint(
        np.linspace(0, binary.size - 1, num=horizon, dtype=np.float32)
    ).astype(np.int64)
    return binary[indices]


def stabilize_observation_progress_anchor(
    previous_cursor: int, candidate: int, forward_only: bool
) -> int:
    """Prevent a noisy visual phase estimate from rewinding an active route."""
    previous_cursor = int(previous_cursor)
    candidate = int(candidate)
    if previous_cursor < 0 or candidate < 0:
        raise ValueError("trajectory cursors must be non-negative")
    return max(previous_cursor, candidate) if forward_only else candidate


def completed_gripper_close_open(
    gripper_route: np.ndarray, cursor: int, live_gripper: float
) -> bool:
    """Detect the post-release phase from the routed gripper state history."""
    route = np.asarray(gripper_route, dtype=np.float32).reshape(-1)
    cursor = int(cursor)
    if route.size == 0 or cursor < 0 or cursor >= route.size:
        raise ValueError("gripper route cursor must index a non-empty route")
    if float(live_gripper) < 0.5 or float(route[cursor]) < 0.5:
        return False
    return bool(np.any(route[: cursor + 1] < 0.5))


def trajectory_episode_index(path: Path) -> int:
    """Return the optimization episode index encoded by episode<N>.npz."""
    stem = Path(path).stem
    prefix = "episode"
    suffix = stem[len(prefix) :] if stem.startswith(prefix) else ""
    if not suffix.isdigit():
        raise ValueError(f"invalid trajectory episode path: {path}")
    return int(suffix)


def parse_task_checkpoint_specs(specs: list[str]) -> dict[str, Path]:
    """Parse repeatable TASK=PATH progress-head routes without silent override."""
    routed: dict[str, Path] = {}
    for spec in specs:
        task, separator, checkpoint = str(spec).partition("=")
        task = task.strip()
        checkpoint = checkpoint.strip()
        if not separator or not task or not checkpoint:
            raise ValueError(
                "task progress checkpoint must use non-empty TASK=PATH syntax"
            )
        if task in routed:
            raise ValueError(f"duplicate task progress checkpoint: {task}")
        routed[task] = Path(checkpoint)
    return routed


def parse_task_float_specs(
    specs: list[str], *, label: str, lower: float, upper: float
) -> dict[str, float]:
    """Parse repeatable TASK=FLOAT overrides without silent replacement."""
    routed: dict[str, float] = {}
    for spec in specs:
        task, separator, raw_value = str(spec).partition("=")
        task = task.strip()
        raw_value = raw_value.strip()
        if not separator or not task or not raw_value:
            raise ValueError(f"{label} must use non-empty TASK=FLOAT syntax")
        if task in routed:
            raise ValueError(f"duplicate {label} for task: {task}")
        try:
            value = float(raw_value)
        except ValueError as error:
            raise ValueError(f"invalid {label} for task {task}") from error
        if not lower <= value <= upper:
            raise ValueError(
                f"{label} for task {task} must be in [{lower}, {upper}]"
            )
        routed[task] = value
    return routed


def parse_task_int_specs(
    specs: list[str], *, label: str, lower: int
) -> dict[str, int]:
    """Parse repeatable TASK=INT overrides without silent replacement."""
    routed: dict[str, int] = {}
    for spec in specs:
        task, separator, raw_value = str(spec).partition("=")
        task = task.strip()
        raw_value = raw_value.strip()
        if not separator or not task or not raw_value:
            raise ValueError(f"{label} must use non-empty TASK=INT syntax")
        if task in routed:
            raise ValueError(f"duplicate {label} for task: {task}")
        try:
            value = int(raw_value)
        except ValueError as error:
            raise ValueError(f"invalid {label} for task {task}") from error
        if value < lower:
            raise ValueError(f"{label} for task {task} must be at least {lower}")
        routed[task] = value
    return routed


KEYPOSE_CONFIG_FIELDS = (
    "window", "threshold", "min_step", "horizon", "cooldown",
    "max_triggers", "limit_scale", "action_scale", "progress_max_advance",
)


def parse_task_keypose_config_specs(specs: list[str]) -> dict[str, dict[str, float | int]]:
    """Parse task-isolated PointRoute trigger settings without global override.

    Syntax is TASK=window,threshold,min_step,horizon,cooldown,max_triggers,
    limit_scale,action_scale,progress_max_advance. Integer-valued fields are
    kept as integers so the result can be consumed directly by the runtime.
    """
    routed: dict[str, dict[str, float | int]] = {}
    integer_fields = {"window", "min_step", "horizon", "cooldown", "max_triggers"}
    for spec in specs:
        task, separator, values = str(spec).partition("=")
        task = task.strip()
        parts = [value.strip() for value in values.split(",")]
        if not separator or not task or len(parts) != len(KEYPOSE_CONFIG_FIELDS):
            raise ValueError(
                "task keypose config must use TASK="
                "window,threshold,min_step,horizon,cooldown,max_triggers,"
                "limit_scale,action_scale,progress_max_advance syntax"
            )
        if task in routed:
            raise ValueError(f"duplicate task keypose config: {task}")
        config: dict[str, float | int] = {}
        try:
            for field, value in zip(KEYPOSE_CONFIG_FIELDS, parts):
                config[field] = int(value) if field in integer_fields else float(value)
        except ValueError as error:
            raise ValueError(f"invalid numeric task keypose config for {task}") from error
        if int(config["window"]) < 2:
            raise ValueError("task keypose window must be at least two")
        if min(int(config["min_step"]), int(config["horizon"])) < 1:
            raise ValueError("task keypose min-step and horizon must be positive")
        if int(config["cooldown"]) < 0 or float(config["threshold"]) < 0.0:
            raise ValueError("task keypose cooldown/threshold cannot be negative")
        if int(config["max_triggers"]) < 0:
            raise ValueError("task keypose max triggers cannot be negative")
        if min(
            float(config["limit_scale"]),
            float(config["action_scale"]),
            float(config["progress_max_advance"]),
        ) <= 0.0:
            raise ValueError("task keypose scales and progress advance must be positive")
        routed[task] = config
    return routed


def load_task_point_route_bundle(
    checkpoint_path: Path,
    adapter_checkpoint: Path,
    tasks: tuple[str, ...],
    task: str,
    device: torch.device,
) -> dict[str, object]:
    """Load one train-only PointRoute-v4 head for exactly one routed task."""
    checkpoint = load_torch(checkpoint_path)
    if checkpoint.get("schema") != "sparseroute-wam.rlbench-point-route.v4":
        raise ValueError("task-isolated keypose routes require PointRoute-v4")
    if (
        checkpoint.get("source_split") != "train"
        or checkpoint.get("validation_data_used") is not False
        or checkpoint.get("test_data_used") is not False
        or checkpoint.get("progress_source_split") != "train"
        or checkpoint.get("progress_train_episode_range") != [0, 63]
        or checkpoint.get("progress_selection_episode_range") != [64, 71]
    ):
        raise ValueError(
            "task-isolated keypose route violates the nested train-only 0-63/64-71 protocol"
        )
    if tuple(checkpoint.get("tasks", ())) != tasks:
        raise ValueError("task-isolated keypose route/checkpoint vocabulary mismatch")
    if checkpoint.get("adapter_checkpoint_sha256") != file_sha256(adapter_checkpoint):
        raise ValueError("task-isolated keypose route/RLBench adapter SHA256 mismatch")
    available = frozenset(checkpoint.get("enabled_tasks", ()))
    if task not in available:
        raise ValueError(f"task-isolated keypose checkpoint does not enable {task}")
    state_dim = int(checkpoint["state_dim"])
    if state_dim != 9:
        raise ValueError("task-isolated PointRoute-v4 must be progress-conditioned")
    references = checkpoint.get("task_reference_steps")
    if not isinstance(references, dict) or task not in references:
        raise ValueError("task-isolated PointRoute-v4 is missing task reference steps")
    gripper_steps = int(checkpoint.get("gripper_steps", 1))
    route = RLBenchPointRoute(
        state_dim=state_dim,
        tasks=len(tasks),
        rank=int(checkpoint["rank"]),
        point_width=int(checkpoint["point_width"]),
        queries=int(checkpoint["queries"]),
        gripper_steps=gripper_steps,
    ).to(device)
    route.load_state_dict(checkpoint["route"], strict=True)
    route.eval()
    progress_config = checkpoint.get("progress_estimator_config")
    progress_state = checkpoint.get("progress_estimator")
    if not isinstance(progress_config, dict) or not isinstance(progress_state, dict):
        raise ValueError("task-isolated PointRoute-v4 is missing its progress estimator")
    if int(progress_config.get("state_dim", -1)) != 8:
        raise ValueError("task-isolated progress estimator must consume 8-D state")
    progress = RLBenchObservationProgress(
        state_dim=8,
        tasks=len(tasks),
        rank=int(progress_config["rank"]),
        point_width=int(progress_config["point_width"]),
        queries=int(progress_config["queries"]),
    ).to(device)
    progress.load_state_dict(progress_state, strict=True)
    progress.eval()
    return {
        "route": route,
        "kind": "point",
        "observation_progress": progress,
        "target_mean": np.asarray(checkpoint["target_mean"], dtype=np.float32),
        "target_std": np.asarray(checkpoint["target_std"], dtype=np.float32),
        "target_abs_q995": np.asarray(checkpoint["target_abs_q995"], dtype=np.float32),
        "gripper_steps": gripper_steps,
        "state_dim": state_dim,
        "reference_steps": {str(name): float(value) for name, value in references.items()},
        "grid_size": int(checkpoint["point_grid_size"]),
        "world_context_kind": "context",
    }


def red_target_measurement(image: np.ndarray) -> dict[str, float]:
    """Measure the variation-0 red target from an ordinary front RGB frame."""
    rgb = np.asarray(image, dtype=np.float32)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    strict = (
        (red >= 150.0)
        & (green <= 50.0)
        & (blue <= 50.0)
        & (red >= green * 1.5)
        & (red >= blue * 1.5)
    )
    broad = (
        (red >= 40.0)
        & (green <= 50.0)
        & (blue <= 50.0)
        & (red >= green * 1.2 + 5.0)
        & (red >= blue * 1.2 + 5.0)
    )
    if int(strict.sum()) < 4:
        raise ValueError("red reach target is not visible in the front image")
    seen = np.zeros(broad.shape, dtype=bool)
    best_component: list[tuple[int, int]] = []
    best_overlap = -1
    height, width = broad.shape
    for seed_y, seed_x in zip(*np.nonzero(strict)):
        if seen[seed_y, seed_x] or not broad[seed_y, seed_x]:
            continue
        component = [(int(seed_y), int(seed_x))]
        seen[seed_y, seed_x] = True
        for y, x in component:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if (
                        0 <= yy < height
                        and 0 <= xx < width
                        and broad[yy, xx]
                        and not seen[yy, xx]
                    ):
                        seen[yy, xx] = True
                        component.append((yy, xx))
        overlap = sum(bool(strict[y, x]) for y, x in component)
        if overlap > best_overlap:
            best_component, best_overlap = component, overlap
    mask = np.zeros(broad.shape, dtype=bool)
    for y, x in best_component:
        mask[y, x] = True
    ys, xs = np.nonzero(mask)
    if xs.size < 4:
        raise ValueError("red reach target is not visible in the front image")
    return {
        "pixel_u": float(xs.mean()),
        "pixel_v": float(ys.mean()),
        "u": float(xs.mean() / max(width - 1, 1) * 2.0 - 1.0),
        "v": float(ys.mean() / max(height - 1, 1) * 2.0 - 1.0),
        "area_fraction": float(xs.size / (height * width)),
        "spread_x": float(xs.std() / max(width - 1, 1)),
        "spread_y": float(ys.std() / max(height - 1, 1)),
    }


def reach_target_depth_features(measurement: dict[str, float]) -> np.ndarray:
    u, v = measurement["u"], measurement["v"]
    area = max(measurement["area_fraction"], 1e-8)
    return np.asarray(
        [
            1.0,
            1.0 / np.sqrt(area),
            np.log(area),
            u,
            v,
            u * u,
            u * v,
            v * v,
            measurement["spread_x"],
            measurement["spread_y"],
        ],
        dtype=np.float64,
    )


def predict_reach_target_xyz(image: np.ndarray, calibration: dict) -> np.ndarray:
    """Ground the target in world coordinates using RGB only at runtime."""
    measurement = red_target_measurement(image)
    coefficients = np.asarray(calibration["coefficients"], dtype=np.float64)
    intrinsics = np.asarray(calibration["front_camera_intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(calibration["front_camera_extrinsics"], dtype=np.float64)
    pixel = np.asarray(
        [measurement["pixel_u"], measurement["pixel_v"], 1.0], dtype=np.float64
    )
    camera_direction = np.linalg.solve(intrinsics, pixel)
    world_direction = extrinsics[:3, :3] @ camera_direction
    world_direction /= np.linalg.norm(world_direction)
    depth = float(reach_target_depth_features(measurement) @ coefficients)
    return (extrinsics[:3, 3] + depth * world_direction).astype(np.float32)


def update_gripper_latch(
    task_name: str | None,
    commanded_gripper: float,
    latch_tasks: frozenset[str],
    currently_latched: bool,
) -> tuple[float, bool]:
    """Keep grasp-required tasks closed after their first close event.

    The task list is fitted from train-split demonstrations.  Tasks absent from
    the list retain the checkpoint's exact gripper command.
    """
    if task_name not in latch_tasks:
        return float(commanded_gripper), False
    latched = bool(currently_latched or commanded_gripper < 0.5)
    return (0.0 if latched else 1.0), latched


def detect_ee_stagnation(
    ee_history: deque[np.ndarray], window: int, threshold_m: float
) -> bool:
    """Detect low net Cartesian progress from observable end-effector poses."""
    if window < 2 or len(ee_history) < window:
        return False
    points = np.stack(list(ee_history)[-window:]).astype(np.float32)
    return float(np.linalg.norm(points[-1] - points[0])) <= float(threshold_m)


def should_trigger_correction_gate(
    task_name: str,
    gate_tasks: frozenset[str],
    ee_history: deque[np.ndarray],
    policy_step: int,
    window: int,
    threshold_m: float,
    min_step: int,
    remaining: int,
    cooldown_remaining: int,
    after_contact_recovery: bool = False,
    contact_recovery_trigger_count: int = 0,
    contact_recovery_remaining: int = 0,
) -> bool:
    if task_name not in gate_tasks or remaining != 0 or cooldown_remaining != 0:
        return False
    if policy_step < min_step or contact_recovery_remaining != 0:
        return False
    if after_contact_recovery and contact_recovery_trigger_count < 1:
        return False
    return detect_ee_stagnation(ee_history, window, threshold_m)


def contact_recovery_delta(
    task_name: str | None,
    ee_xyz: np.ndarray,
    gripper: float,
    calibration: dict[str, dict[str, np.ndarray]],
    max_distance_m: float,
    max_step_m: float,
    neighbors: int = 8,
) -> tuple[np.ndarray | None, float | None]:
    """Retrieve a train-only local expert direction for a stalled task.

    Matching uses only task identity, the observable Cartesian EE position and
    the observable gripper state.  The returned direction is clipped to the
    same short-step regime used by the closed-loop controller.
    """
    if task_name not in calibration:
        return None, None
    route = calibration[task_name]
    positions = route["ee_xyz"]
    deltas = route["delta_xyz"]
    route_gripper = route["gripper"]
    if len(positions) == 0:
        return None, None
    grip_mask = np.abs(route_gripper - float(gripper)) < 0.5
    candidates = np.flatnonzero(grip_mask)
    if candidates.size == 0:
        candidates = np.arange(len(positions))
    distances = np.linalg.norm(positions[candidates] - np.asarray(ee_xyz)[:3], axis=1)
    order = np.argsort(distances)[: max(1, min(int(neighbors), len(distances)))]
    selected = candidates[order]
    nearest = float(distances[order[0]])
    if nearest > float(max_distance_m):
        return None, nearest
    scale = max(float(np.median(distances[order])), 1e-3)
    weights = np.exp(-np.square(distances[order] / scale))
    weights /= max(float(weights.sum()), 1e-8)
    delta = np.sum(deltas[selected] * weights[:, None], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(delta))
    if norm <= 1e-6:
        return None, nearest
    if max_step_m > 0.0 and norm > max_step_m:
        delta *= float(max_step_m) / norm
    return delta, nearest


def contact_recovery_target(
    task_name: str | None,
    ee_pose: np.ndarray,
    gripper: float,
    calibration: dict[str, dict[str, np.ndarray]],
    max_distance_m: float,
    max_step_m: float,
    orientation_weight_m_per_rad: float,
    neighbors: int = 8,
    min_progress: float = 0.0,
    progress_slack: float = 0.02,
) -> tuple[np.ndarray | None, float | None, float | None, float | None]:
    """Retrieve an orientation-aware local expert EE target from train data."""
    if task_name not in calibration or "ee_quat" not in calibration[task_name]:
        return None, None, None, None
    route = calibration[task_name]
    positions = route["ee_xyz"]
    quaternions = route["ee_quat"]
    route_gripper = route["gripper"]
    if len(positions) == 0:
        return None, None, None, None
    current = np.asarray(ee_pose, dtype=np.float32).reshape(-1)
    current_quat = current[3:7] / max(float(np.linalg.norm(current[3:7])), 1e-8)
    grip_mask = np.abs(route_gripper - float(gripper)) < 0.5
    progress = route.get("progress")
    progress_mask = (
        progress >= float(min_progress) - float(progress_slack)
        if progress is not None
        else np.ones(len(positions), dtype=bool)
    )
    candidates = np.flatnonzero(grip_mask & progress_mask)
    if candidates.size == 0:
        candidates = np.flatnonzero(progress_mask)
    if candidates.size == 0:
        candidates = np.arange(len(positions))
    position_distances = np.linalg.norm(positions[candidates] - current[:3], axis=1)
    dots = np.abs(quaternions[candidates] @ current_quat)
    angular_distances = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    combined = np.sqrt(
        np.square(position_distances)
        + np.square(float(orientation_weight_m_per_rad) * angular_distances)
    )
    order = np.argsort(combined)[: max(1, min(int(neighbors), len(combined)))]
    selected = candidates[order]
    nearest_position = float(position_distances[order[0]])
    nearest_angle = float(angular_distances[order[0]])
    if nearest_position > float(max_distance_m):
        return None, nearest_position, nearest_angle, None
    scale = max(float(np.median(combined[order])), 1e-3)
    weights = np.exp(-np.square(combined[order] / scale))
    weights /= max(float(weights.sum()), 1e-8)
    target_xyz = np.sum(route["target_xyz"][selected] * weights[:, None], axis=0)
    delta = target_xyz - current[:3]
    norm = float(np.linalg.norm(delta))
    if norm <= 1e-6:
        return None, nearest_position, nearest_angle, None
    if max_step_m > 0.0 and norm > max_step_m:
        delta *= float(max_step_m) / norm
    target_xyz = current[:3] + delta
    target_quaternions = route["target_quat"][selected].copy()
    reference = target_quaternions[0]
    signs = np.where(target_quaternions @ reference < 0.0, -1.0, 1.0)
    target_quaternion = np.sum(
        target_quaternions * signs[:, None] * weights[:, None], axis=0
    )
    target_quaternion /= max(float(np.linalg.norm(target_quaternion)), 1e-8)
    target_gripper = float(np.sum(route["target_gripper"][selected] * weights) >= 0.5)
    target = np.concatenate([target_xyz, target_quaternion, [target_gripper]]).astype(np.float32)
    target_progress = (
        float(np.sum(route["target_progress"][selected] * weights))
        if "target_progress" in route
        else None
    )
    return target, nearest_position, nearest_angle, target_progress


def visual_contact_recovery_target(
    task_name: str | None,
    ee_pose: np.ndarray,
    gripper: float,
    visual_feature: np.ndarray,
    calibration: dict[str, dict[str, np.ndarray]],
    max_distance_m: float,
    max_step_m: float,
    orientation_weight_m_per_rad: float,
    visual_weight_m: float,
    pose_candidates: int = 256,
    neighbors: int = 8,
    min_progress: float = 0.0,
    progress_slack: float = 0.02,
) -> tuple[np.ndarray | None, float | None, float | None, float | None, float | None]:
    """Retrieve a train-only expert target using vision to disambiguate phase.

    Cartesian pose first creates a local candidate set.  Cosine distance in the
    frozen visual backbone space then distinguishes visually different object
    configurations that share nearly identical end-effector poses.  No
    simulator state, reward, validation observation, or test observation is
    consumed by this route.
    """
    if task_name not in calibration:
        return None, None, None, None, None
    route = calibration[task_name]
    required = {
        "ee_xyz", "ee_quat", "gripper", "target_xyz", "target_quat",
        "target_gripper", "visual",
    }
    if not required.issubset(route):
        return None, None, None, None, None
    positions = route["ee_xyz"]
    if len(positions) == 0:
        return None, None, None, None, None
    current = np.asarray(ee_pose, dtype=np.float32).reshape(-1)
    current_quat = current[3:7] / max(float(np.linalg.norm(current[3:7])), 1e-8)
    current_visual = np.asarray(visual_feature, dtype=np.float32).reshape(-1)
    current_visual /= max(float(np.linalg.norm(current_visual)), 1e-8)
    route_gripper = route["gripper"]
    progress = route.get("progress")
    progress_mask = (
        progress >= float(min_progress) - float(progress_slack)
        if progress is not None
        else np.ones(len(positions), dtype=bool)
    )
    grip_mask = np.abs(route_gripper - float(gripper)) < 0.5
    candidates = np.flatnonzero(progress_mask & grip_mask)
    if candidates.size == 0:
        candidates = np.flatnonzero(progress_mask)
    if candidates.size == 0:
        candidates = np.arange(len(positions))

    position_distances = np.linalg.norm(positions[candidates] - current[:3], axis=1)
    dots = np.abs(route["ee_quat"][candidates] @ current_quat)
    angular_distances = 2.0 * np.arccos(np.clip(dots, 0.0, 1.0))
    pose_distance = np.sqrt(
        np.square(position_distances)
        + np.square(float(orientation_weight_m_per_rad) * angular_distances)
    )
    pose_order = np.argsort(pose_distance)[
        : max(1, min(int(pose_candidates), len(pose_distance)))
    ]
    local = candidates[pose_order]
    local_visual = np.asarray(route["visual"][local], dtype=np.float32)
    local_visual /= np.maximum(np.linalg.norm(local_visual, axis=1, keepdims=True), 1e-8)
    cosine_distance = np.clip(1.0 - local_visual @ current_visual, 0.0, 2.0)
    combined = np.sqrt(
        np.square(pose_distance[pose_order])
        + np.square(float(visual_weight_m) * np.sqrt(cosine_distance))
    )
    order = np.argsort(combined)[: max(1, min(int(neighbors), len(combined)))]
    selected = local[order]
    nearest_position = float(position_distances[pose_order[order[0]]])
    nearest_angle = float(angular_distances[pose_order[order[0]]])
    nearest_visual = float(cosine_distance[order[0]])
    if nearest_position > float(max_distance_m):
        return None, nearest_position, nearest_angle, nearest_visual, None

    scale = max(float(np.median(combined[order])), 1e-3)
    weights = np.exp(-np.square(combined[order] / scale))
    weights /= max(float(weights.sum()), 1e-8)
    target_xyz = np.sum(route["target_xyz"][selected] * weights[:, None], axis=0)
    delta = target_xyz - current[:3]
    norm = float(np.linalg.norm(delta))
    if norm <= 1e-6:
        return None, nearest_position, nearest_angle, nearest_visual, None
    if max_step_m > 0.0 and norm > max_step_m:
        delta *= float(max_step_m) / norm
    target_xyz = current[:3] + delta
    target_quaternions = route["target_quat"][selected].copy()
    reference = target_quaternions[0]
    signs = np.where(target_quaternions @ reference < 0.0, -1.0, 1.0)
    target_quaternion = np.sum(
        target_quaternions * signs[:, None] * weights[:, None], axis=0
    )
    target_quaternion /= max(float(np.linalg.norm(target_quaternion)), 1e-8)
    target_gripper = float(
        np.sum(route["target_gripper"][selected] * weights) >= 0.5
    )
    target_progress = (
        float(np.sum(route["target_progress"][selected] * weights))
        if "target_progress" in route
        else None
    )
    target = np.concatenate(
        [target_xyz, target_quaternion, [target_gripper]]
    ).astype(np.float32)
    return target, nearest_position, nearest_angle, nearest_visual, target_progress


class Policy:
    def __init__(self, args: argparse.Namespace, action_adapter) -> None:
        self.args = args
        self.action_adapter = action_adapter
        self.device = torch.device(
            args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = load_torch(args.adapter_checkpoint)
        if checkpoint.get("schema") != "sparseroute-wam.ei-rlbench-adapter.v1":
            raise ValueError("unsupported EI-WAM RLBench adapter checkpoint")
        base_path = Path(args.base_checkpoint or checkpoint["base_checkpoint"])
        base_checkpoint = load_torch(base_path)
        self.model = RLBenchIsolatedSparseRouteWAM(
            build_backbone(base_checkpoint),
            rlbench_tasks=int(checkpoint["ei_config"]["rlbench_tasks"]),
            rlbench_state_dim=int(checkpoint["ei_config"]["rlbench_state_dim"]),
            latent_action_dim=int(checkpoint["ei_config"]["latent_action_dim"]),
            adapter_rank=int(checkpoint["ei_config"]["adapter_rank"]),
            phase_classes=int(checkpoint["ei_config"]["phase_classes"]),
            spatial_grid_size=int(checkpoint["ei_config"].get("spatial_grid_size", 0)),
            highres_query_grid_size=int(
                checkpoint["ei_config"].get("highres_query_grid_size", 0)
            ),
            spatial_encoder_kind=str(
                checkpoint["ei_config"].get("spatial_encoder_kind", "flat")
            ),
            task_action_rank=int(checkpoint["ei_config"].get("task_action_rank", 0)),
            isolated_action_rank=int(checkpoint["ei_config"].get("isolated_action_rank", 0)),
            isolated_action_max_delta=float(
                checkpoint["ei_config"].get("isolated_action_max_delta", 2.0)
            ),
            action_tempo_hidden=int(checkpoint["ei_config"].get("action_tempo_hidden", 0)),
            action_tempo_mean_xyz=checkpoint["ei_config"].get("action_tempo_mean_xyz"),
            action_tempo_std_xyz=checkpoint["ei_config"].get("action_tempo_std_xyz"),
            action_residual_hidden=int(checkpoint["ei_config"].get("action_residual_hidden", 0)),
            action_residual_mean_xyz=checkpoint["ei_config"].get("action_residual_mean_xyz"),
            action_residual_std_xyz=checkpoint["ei_config"].get("action_residual_std_xyz"),
            action_residual_max_m=float(checkpoint["ei_config"].get("action_residual_max_m", 0.025)),
            goal_direction_hidden=int(checkpoint["ei_config"].get("goal_direction_hidden", 0)),
            goal_residual_hidden=int(checkpoint["ei_config"].get("goal_residual_hidden", 0)),
            goal_residual_std_xyz=checkpoint["ei_config"].get("goal_residual_std_xyz"),
            goal_residual_max_m=float(checkpoint["ei_config"].get("goal_residual_max_m", 0.025)),
            goal_task_route_rank=int(checkpoint["ei_config"].get("goal_task_route_rank", 0)),
            goal_task_route_hidden=int(checkpoint["ei_config"].get("goal_task_route_hidden", 64)),
            goal_task_route_std_xyz=checkpoint["ei_config"].get("goal_task_route_std_xyz"),
            goal_task_route_max_m=float(checkpoint["ei_config"].get("goal_task_route_max_m", 0.04)),
            goal_task_route_gripper=bool(checkpoint["ei_config"].get("goal_task_route_gripper", False)),
            goal_task_route_max_gripper_logit=float(
                checkpoint["ei_config"].get("goal_task_route_max_gripper_logit", 8.0)
            ),
        ).to(self.device)
        self.model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
        self.model.eval()
        self.contact_goal_heatmap = None
        self.contact_goal_adapter = None
        self.contact_goal_heatmap_payload = None
        self.contact_goal_decoder = "global_mean"
        self.contact_goal_learn_rotation = False
        self.contact_goal_tasks = frozenset()
        self.wrist_contact_gate = None
        self.wrist_contact_gate_payload = None
        self.wrist_contact_gate_threshold = float(args.wrist_contact_gate_threshold)
        contact_goal_path = getattr(args, "contact_goal_adapter_checkpoint", None)
        if contact_goal_path is not None:
            contact_goal_payload = load_torch(contact_goal_path)
            if (contact_goal_payload.get("schema") != "eiwam.rlbench.contact-goal-adapter.v1"
                    or contact_goal_payload.get("source_split") not in {
                        "train_0_to_63", "train_0_to_63_plus_trainonly_recovery"}
                    or contact_goal_payload.get("selection_split") != "offline_64_to_71"
                    or contact_goal_payload.get("test_used") is not False
                    or not set(contact_goal_payload.get("tasks", ())) <= set(checkpoint["tasks"])
                    or Path(contact_goal_payload["base_adapter_checkpoint"]).resolve()
                    != Path(args.adapter_checkpoint).resolve()):
                raise ValueError("invalid train-only contact goal adapter")
            heatmap_payload = load_torch(contact_goal_payload["heatmap_checkpoint"])
            if (heatmap_payload.get("schema") != "eiwam.rlbench.contact-heatmap-probe.v1"
                    or heatmap_payload.get("source_split") != "train_0_to_63"
                    or heatmap_payload.get("test_used") is not False):
                raise ValueError("invalid train-only contact heatmap")
            heatmap = ContactHeatmap().to(self.device).eval()
            heatmap.load_state_dict(heatmap_payload["state_dict"], strict=True)
            action_mode = contact_goal_payload.get("action_mode", "residual")
            gripper_mode = contact_goal_payload.get("gripper_mode", "additive")
            self.contact_goal_learn_rotation = bool(
                contact_goal_payload.get("learn_rotation", False))
            self.contact_goal_decoder = contact_goal_payload.get("goal_decoder", "global_mean")
            if self.contact_goal_decoder not in {"global_mean", "local_peak"}:
                raise ValueError("invalid contact goal decoder")
            adapter = ContactGoalAdapter(
                action_mode, gripper_mode,
                self.contact_goal_learn_rotation).to(self.device).eval()
            adapter.load_state_dict(contact_goal_payload["state_dict"], strict=True)
            for module in (heatmap, adapter):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
            self.contact_goal_heatmap = heatmap
            self.contact_goal_adapter = adapter
            self.contact_goal_heatmap_payload = heatmap_payload
            self.contact_goal_tasks = frozenset(contact_goal_payload["tasks"])
            print("[eiwam-rlbench] train-only learned contact-goal adapter active "
                  f"tasks={sorted(self.contact_goal_tasks)} "
                  f"parameters={sum(p.numel() for p in heatmap.parameters()) + sum(p.numel() for p in adapter.parameters())}",
                  flush=True)
        wrist_gate_path = getattr(args, "wrist_contact_gate_checkpoint", None)
        if wrist_gate_path is not None:
            if self.contact_goal_heatmap is None:
                raise ValueError("wrist contact gate requires the contact-goal adapter")
            wrist_payload = load_torch(wrist_gate_path)
            if (wrist_payload.get("schema") != "eiwam.rlbench.wrist-contact-gate.v1"
                    or wrist_payload.get("test_used") is not False
                    or Path(wrist_payload["heatmap_checkpoint"]).resolve()
                    != Path(contact_goal_payload["heatmap_checkpoint"]).resolve()):
                raise ValueError("invalid train-only wrist contact gate")
            gate = WristContactGate().to(self.device).eval()
            gate.load_state_dict(wrist_payload["state_dict"], strict=True)
            for parameter in gate.parameters():
                parameter.requires_grad_(False)
            self.wrist_contact_gate = gate
            self.wrist_contact_gate_payload = wrist_payload
            if not 0.0 < self.wrist_contact_gate_threshold < 1.0:
                raise ValueError("wrist contact gate threshold must be in (0,1)")
            print("[eiwam-rlbench] train-only wrist contact gate active "
                  f"threshold={self.wrist_contact_gate_threshold:.3f} "
                  f"parameters={sum(p.numel() for p in gate.parameters())}", flush=True)
        local_waypoint_payload = checkpoint.get("local_waypoint_probe")
        if local_waypoint_payload is not None:
            if not set(local_waypoint_payload.get("tasks", [])) <= set(checkpoint["tasks"]):
                raise ValueError("local waypoint probe task vocabulary is incompatible")
            count = self.model.attach_local_waypoint_probe(local_waypoint_payload)
            print("[eiwam-rlbench] frozen learned local-waypoint route active "
                  f"parameters={count}", flush=True)
        gate_path = getattr(args, "onpolicy_route_gate_checkpoint", None)
        if gate_path is not None:
            gate_checkpoint = load_torch(gate_path)
            if (
                gate_checkpoint.get("schema") != "sparseroute-wam.rlbench-onpolicy-gate-probe.v1"
                or gate_checkpoint.get("source_split") != "train_only"
                or gate_checkpoint.get("official_validation_used") is not False
                or gate_checkpoint.get("sealed_test_used") is not False
                or not set(gate_checkpoint.get("tasks", [])) <= set(checkpoint["tasks"])
                or self.model.goal_task_route_rank <= 0
            ):
                raise ValueError("invalid train-only on-policy route gate or missing learned route")
            gate_state = gate_checkpoint["model"]
            width = int(gate_state["1.weight"].shape[0])
            if int(gate_state["1.weight"].shape[1]) != self.model.hidden:
                raise ValueError("on-policy gate context width does not match the WAM")
            gate = torch.nn.Sequential(
                torch.nn.LayerNorm(self.model.hidden),
                torch.nn.Linear(self.model.hidden, width),
                torch.nn.SiLU(),
                torch.nn.Linear(width, 1),
            ).to(self.device)
            gate.load_state_dict(gate_state, strict=True)
            gate.eval()
            for parameter in gate.parameters():
                parameter.requires_grad_(False)
            self.model.onpolicy_route_gate = gate
            print("[eiwam-rlbench] frozen train-only learned on-policy route gate active "
                  f"parameters={sum(p.numel() for p in gate.parameters())}", flush=True)
        self.waypoint_action_mixer = None
        self.waypoint_action_probe = None
        self.waypoint_action_mixer_tasks = set()
        mixer_path = getattr(args, "waypoint_action_mixer_checkpoint", None)
        if mixer_path is not None:
            mixer_checkpoint = load_torch(mixer_path)
            waypoint_checkpoint = mixer_checkpoint.get("waypoint_probe", {})
            if (mixer_checkpoint.get("schema") != "sparseroute-wam.rlbench-waypoint-action-mixer.v1"
                    or waypoint_checkpoint.get("schema") != "sparseroute-wam.rlbench-local-waypoint-probe.v1"
                    or int(waypoint_checkpoint.get("horizon", 0)) != 16
                    or not set(mixer_checkpoint.get("tasks", [])) <= set(checkpoint["tasks"])):
                raise ValueError("invalid learned waypoint action mixer")
            probe_state = waypoint_checkpoint["state_dict"]
            probe_width = int(probe_state["1.weight"].shape[0])
            probe = torch.nn.Sequential(
                torch.nn.LayerNorm(self.model.hidden),
                torch.nn.Linear(self.model.hidden, probe_width),
                torch.nn.SiLU(), torch.nn.Linear(probe_width, 3),
            ).to(self.device).eval()
            probe.load_state_dict(probe_state, strict=True)
            mixer_state = mixer_checkpoint["state_dict"]
            mixer_width = int(mixer_state["1.weight"].shape[0])
            mixer = torch.nn.Sequential(
                torch.nn.LayerNorm(self.model.hidden + 6),
                torch.nn.Linear(self.model.hidden + 6, mixer_width),
                torch.nn.SiLU(), torch.nn.Linear(mixer_width, 1),
            ).to(self.device).eval()
            mixer.load_state_dict(mixer_state, strict=True)
            for module in (probe, mixer):
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
            self.waypoint_action_probe = probe
            self.waypoint_action_mixer = mixer
            self.waypoint_action_mixer_tasks = set(mixer_checkpoint["tasks"])
            print("[eiwam-rlbench] frozen learned waypoint-action mixer active "
                  f"parameters={sum(p.numel() for p in probe.parameters()) + sum(p.numel() for p in mixer.parameters())}",
                  flush=True)
        self.put_dualview_delta_expert = None
        self.put_route_relative_residual_expert = None
        self.put_carry_endpoint_expert = None
        self.put_carry_pose_expert = None
        self.plug_dualview_delta_expert = None
        self.open_fridge_dualview_delta_expert = None
        self.open_fridge_dualview_delta_expert_secondary = None
        if (
            args.trajectory_route_put_dualview_regrasp
            and args.trajectory_route_put_dualview_delta_expert is None
        ):
            raise ValueError(
                "Put dual-view regrasp requires a dual-view delta expert"
            )
        if (
            args.trajectory_route_put_dualview_regrasp_alternate_rank
            and not args.trajectory_route_put_dualview_regrasp
        ):
            raise ValueError(
                "Put dual-view alternate-rank regrasp requires regrasp mode"
            )
        if args.trajectory_route_put_dualview_delta_expert is not None:
            self.put_dualview_delta_expert = PutDualViewDeltaRuntime(
                args.trajectory_route_put_dualview_delta_expert, self.device
            )
            if not 0.0 <= args.trajectory_route_put_dualview_release_threshold <= 1.0:
                raise ValueError("Put dual-view release threshold must be in [0, 1]")
            if not 1 <= args.trajectory_route_put_dualview_max_block_steps <= 32:
                raise ValueError("Put dual-view maximum block steps must be in [1, 32]")
            print(
                "[eiwam-rlbench] train-only Put dual-view sparse dynamics "
                f"expert active parameters={self.put_dualview_delta_expert.parameter_count} "
                f"threshold={args.trajectory_route_put_dualview_release_threshold:.3f} "
                f"max_block_steps={args.trajectory_route_put_dualview_max_block_steps}",
                flush=True,
            )
        if args.trajectory_route_put_relative_residual_expert is not None:
            self.put_route_relative_residual_expert = PutRouteRelativeResidualRuntime(
                args.trajectory_route_put_relative_residual_expert, self.device
            )
            print(
                "[eiwam-rlbench] train-only Put route-relative sparse residual "
                f"expert active parameters={self.put_route_relative_residual_expert.parameter_count}",
                flush=True,
            )
        if args.trajectory_route_put_carry_endpoint_expert is not None:
            self.put_carry_endpoint_expert = PutCarryEndpointRuntime(
                args.trajectory_route_put_carry_endpoint_expert, self.device
            )
            print(
                "[eiwam-rlbench] train-only Put carry endpoint sparse expert "
                f"active parameters={self.put_carry_endpoint_expert.parameter_count}",
                flush=True,
            )
        if args.trajectory_route_put_carry_pose_expert is not None:
            self.put_carry_pose_expert = PutCarryPoseRuntime(
                args.trajectory_route_put_carry_pose_expert, self.device
            )
            print(
                "[eiwam-rlbench] train-only Put carry SE(3) sparse expert "
                f"active parameters={self.put_carry_pose_expert.parameter_count}",
                flush=True,
            )
        if args.trajectory_route_plug_dualview_delta_expert is not None:
            self.plug_dualview_delta_expert = PutDualViewDeltaRuntime(
                args.trajectory_route_plug_dualview_delta_expert,
                self.device,
                expected_task="plug_charger_in_power_supply",
            )
            if not 0.0 <= args.trajectory_route_plug_dualview_release_threshold <= 1.0:
                raise ValueError("Plug dual-view release threshold must be in [0, 1]")
            if not 1 <= args.trajectory_route_plug_dualview_max_block_steps <= 32:
                raise ValueError("Plug dual-view maximum block steps must be in [1, 32]")
            print(
                "[eiwam-rlbench] train-only Plug dual-view sparse dynamics "
                f"expert active parameters={self.plug_dualview_delta_expert.parameter_count} "
                f"threshold={args.trajectory_route_plug_dualview_release_threshold:.3f} "
                f"max_block_steps={args.trajectory_route_plug_dualview_max_block_steps}",
                flush=True,
            )
        if args.trajectory_route_open_fridge_dualview_delta_expert is not None:
            self.open_fridge_dualview_delta_expert = PutDualViewDeltaRuntime(
                args.trajectory_route_open_fridge_dualview_delta_expert,
                self.device,
                expected_task="open_fridge",
            )
            print(
                "[eiwam-rlbench] train-only OpenFridge dual-view sparse "
                "dynamics expert active parameters="
                f"{self.open_fridge_dualview_delta_expert.parameter_count}",
                flush=True,
            )
        if (
            args.trajectory_route_open_fridge_dualview_delta_expert_secondary
            is not None
        ):
            self.open_fridge_dualview_delta_expert_secondary = PutDualViewDeltaRuntime(
                args.trajectory_route_open_fridge_dualview_delta_expert_secondary,
                self.device,
                expected_task="open_fridge",
            )
            print(
                "[eiwam-rlbench] secondary train-only OpenFridge sparse dynamics "
                "expert active parameters="
                f"{self.open_fridge_dualview_delta_expert_secondary.parameter_count}",
                flush=True,
            )
        if (
            args.trajectory_route_plug_dualview_candidate_planner
            and self.plug_dualview_delta_expert is None
        ):
            raise ValueError("Plug dual-view candidate planner requires an expert")
        if (
            args.trajectory_route_plug_dualview_precontact_planner
            and self.plug_dualview_delta_expert is None
        ):
            raise ValueError("Plug dual-view precontact planner requires an expert")
        if not 2 <= args.trajectory_route_plug_dualview_candidate_stall_steps <= 64:
            raise ValueError("Plug candidate stall steps must be in [2, 64]")
        if not 1 <= args.trajectory_route_plug_dualview_candidate_hold_steps <= 64:
            raise ValueError("Plug candidate hold steps must be in [1, 64]")
        if not 0.0005 <= args.trajectory_route_plug_dualview_candidate_offset <= 0.005:
            raise ValueError("Plug candidate offset must be in [0.5, 5.0] mm")
        if (
            args.trajectory_route_plug_dualview_action_head
            and self.plug_dualview_delta_expert is None
        ):
            raise ValueError("Plug dual-view action head requires an expert")
        if not 2 <= args.trajectory_route_plug_dualview_action_stall_steps <= 64:
            raise ValueError("Plug action-head stall steps must be in [2, 64]")
        if not 1 <= args.trajectory_route_plug_dualview_action_max_steps <= 128:
            raise ValueError("Plug action-head maximum steps must be in [1, 128]")
        if not 0.0 <= args.trajectory_route_plug_dualview_action_weight <= 1.0:
            raise ValueError("Plug action-head weight must be in [0, 1]")
        if not 0.001 <= args.trajectory_route_plug_dualview_action_max_step <= 0.04:
            raise ValueError("Plug action-head maximum step must be in [1, 40] mm")
        if (
            args.trajectory_route_put_dualview_action_head
            and self.put_dualview_delta_expert is None
        ):
            raise ValueError("Put dual-view action head requires an expert")
        if not 1 <= args.trajectory_route_put_dualview_action_max_steps <= 32:
            raise ValueError("Put action-head maximum steps must be in [1, 32]")
        if not 0.0 <= args.trajectory_route_put_dualview_action_weight <= 1.0:
            raise ValueError("Put action-head weight must be in [0, 1]")
        if not 0.001 <= args.trajectory_route_put_dualview_action_max_step <= 0.04:
            raise ValueError("Put action-head maximum step must be in [1, 40] mm")
        if not 1 <= args.trajectory_route_put_relative_residual_max_steps <= 32:
            raise ValueError("Put route-relative maximum steps must be in [1, 32]")
        if not 0 <= args.trajectory_route_put_relative_terminal_window <= 128:
            raise ValueError("Put route-relative terminal window must be in [0, 128]")
        if not 0.0 <= args.trajectory_route_put_relative_residual_weight <= 1.0:
            raise ValueError("Put route-relative residual weight must be in [0, 1]")
        if not 0.001 <= args.trajectory_route_put_relative_residual_max_step <= 0.04:
            raise ValueError("Put route-relative maximum step must be in [1, 40] mm")
        if (
            self.put_route_relative_residual_expert is not None
            and args.trajectory_route_put_dualview_action_head
        ):
            raise ValueError("Put relative residual and legacy action heads are mutually exclusive")
        if (
            args.trajectory_route_open_fridge_dualview_action_head
            and self.open_fridge_dualview_delta_expert is None
        ):
            raise ValueError("OpenFridge action head requires an expert")
        if not 1 <= args.trajectory_route_open_fridge_dualview_action_stall_steps <= 64:
            raise ValueError("OpenFridge action-head stall steps must be in [1, 64]")
        if not 1 <= args.trajectory_route_open_fridge_dualview_action_max_steps <= 64:
            raise ValueError("OpenFridge action-head maximum steps must be in [1, 64]")
        if not 0.0 <= args.trajectory_route_open_fridge_dualview_action_weight <= 1.0:
            raise ValueError("OpenFridge action-head weight must be in [0, 1]")
        if not 0.001 <= args.trajectory_route_open_fridge_dualview_action_max_step <= 0.04:
            raise ValueError("OpenFridge action-head maximum step must be in [1, 40] mm")
        if (
            args.trajectory_route_open_fridge_dualview_action_max_disagreement < 0.0
            or args.trajectory_route_open_fridge_dualview_action_max_disagreement
            > 0.1
        ):
            raise ValueError(
                "OpenFridge action-head disagreement must be in [0, 0.1] metres"
            )
        self.tasks = tuple(checkpoint["tasks"])
        self.learned_contact_recovery = None
        self.learned_contact_recovery_tasks = frozenset(
            args.learned_contact_recovery_tasks
        )
        if args.learned_contact_recovery_checkpoint is not None:
            recovery_checkpoint = load_torch(
                args.learned_contact_recovery_checkpoint
            )
            if recovery_checkpoint.get("schema") != (
                "sparseroute-wam.rlbench-contact-recovery-adapter.v2"
            ):
                raise ValueError("unsupported learned contact-recovery checkpoint")
            if (
                recovery_checkpoint.get("validation_data_used") is not False
                or recovery_checkpoint.get("test_data_used") is not False
            ):
                raise ValueError(
                    "learned contact recovery must not use validation/test supervision"
                )
            if recovery_checkpoint.get("initial_adapter_sha256") != file_sha256(
                args.adapter_checkpoint
            ):
                raise ValueError(
                    "learned contact recovery/RLBench adapter SHA256 mismatch"
                )
            available_recovery_tasks = frozenset(
                str(task) for task in recovery_checkpoint.get("tasks", ())
            )
            if not self.learned_contact_recovery_tasks:
                self.learned_contact_recovery_tasks = available_recovery_tasks
            if not self.learned_contact_recovery_tasks <= available_recovery_tasks:
                raise ValueError(
                    "learned contact-recovery checkpoint is missing enabled tasks: "
                    f"{sorted(self.learned_contact_recovery_tasks - available_recovery_tasks)}"
                )
            recovery_config = recovery_checkpoint["recovery_config"]
            expected_recovery_dimensions = (
                int(self.model.hidden), len(self.tasks), 6
            )
            observed_recovery_dimensions = (
                int(recovery_config["context_dim"]),
                int(recovery_config["task_count"]),
                int(recovery_config["route_feature_dim"]),
            )
            if observed_recovery_dimensions != expected_recovery_dimensions:
                raise ValueError(
                    "learned contact-recovery dimensions do not match EI-WAM: "
                    f"{observed_recovery_dimensions} != "
                    f"{expected_recovery_dimensions}"
                )
            self.learned_contact_recovery = RLBenchContactRecoveryAdapter(
                int(recovery_config["context_dim"]),
                task_count=int(recovery_config["task_count"]),
                route_feature_dim=int(recovery_config["route_feature_dim"]),
                rank=int(recovery_config["rank"]),
                phase_classes=int(recovery_config["phase_classes"]),
                recovery_horizon=int(recovery_config.get("recovery_horizon", 1)),
                sequence_gripper=bool(
                    recovery_config.get("sequence_gripper", False)
                ),
                max_translation_residual_m=float(
                    recovery_config["max_translation_residual_m"]
                ),
                max_rotation_residual_rad=float(
                    recovery_config["max_rotation_residual_rad"]
                ),
            ).to(self.device)
            self.learned_contact_recovery.load_state_dict(
                recovery_checkpoint["recovery_adapter"], strict=True
            )
            self.learned_contact_recovery.eval()
            print(
                "[eiwam-rlbench] learned train-only contact recovery active "
                f"tasks={sorted(self.learned_contact_recovery_tasks)} "
                f"parameters={self.learned_contact_recovery.parameter_counts()['total']}",
                flush=True,
            )
        elif self.learned_contact_recovery_tasks:
            raise ValueError(
                "learned contact-recovery tasks require their checkpoint"
            )
        unknown_learned_recovery = self.learned_contact_recovery_tasks - set(
            self.tasks
        )
        if unknown_learned_recovery:
            raise ValueError(
                "learned contact-recovery tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_learned_recovery)}"
            )
        if not 0.0 <= args.learned_contact_recovery_threshold <= 1.0:
            raise ValueError("learned contact-recovery threshold must be in [0, 1]")
        if not 0.0 <= args.learned_contact_recovery_weight <= 1.0:
            raise ValueError("learned contact-recovery weight must be in [0, 1]")
        if not 0 <= args.learned_contact_recovery_min_stall_count <= 400:
            raise ValueError(
                "learned contact-recovery minimum stall count must be in [0, 400]"
            )
        if not 0 <= args.learned_contact_recovery_hysteresis_steps <= 8:
            raise ValueError(
                "learned contact-recovery hysteresis steps must be in [0, 8]"
            )
        if not 0.0 <= args.learned_contact_recovery_hysteresis_decay <= 1.0:
            raise ValueError(
                "learned contact-recovery hysteresis decay must be in [0, 1]"
            )
        if not 0.0 <= args.learned_contact_recovery_min_deviation_m <= 0.10:
            raise ValueError(
                "learned contact-recovery minimum deviation must be in [0, 0.10]"
            )
        if not 0.0 <= args.learned_contact_recovery_min_progress <= 1.0:
            raise ValueError(
                "learned contact-recovery minimum progress must be in [0, 1]"
            )
        if not (
            args.learned_contact_recovery_min_progress
            <= args.learned_contact_recovery_max_progress
            <= 1.0
        ):
            raise ValueError(
                "learned contact-recovery maximum progress must be between "
                "the minimum progress and 1"
            )
        # Spatial keypose checkpoints are constructed before the later runtime
        # buffer setup, so establish this checkpoint-derived dimension here.
        self.spatial_grid_size = int(
            checkpoint["ei_config"].get("spatial_grid_size", 0)
        )
        self.keypose_route = None
        self.keypose_route_kind = None
        self.keypose_observation_progress = None
        legacy_keypose_route_tasks = frozenset(args.keypose_route_tasks)
        self.keypose_route_tasks = legacy_keypose_route_tasks
        self.keypose_target_mean = None
        self.keypose_target_std = None
        self.keypose_target_abs_q995 = None
        self.keypose_gripper_steps = 1
        self.point_route_state_dim = 8
        self.point_route_task_reference_steps = None
        task_keypose_checkpoints = parse_task_checkpoint_specs(
            args.keypose_route_task_checkpoint
        )
        self.keypose_route_config_by_task = parse_task_keypose_config_specs(
            args.keypose_route_task_config
        )
        if set(task_keypose_checkpoints) != set(self.keypose_route_config_by_task):
            raise ValueError(
                "task-isolated keypose checkpoints and configs must cover identical tasks"
            )
        self.default_keypose_route_bundle = None
        self.keypose_route_bundle_by_task: dict[str, dict[str, object]] = {}
        self.default_keypose_route_config = {
            "window": int(args.keypose_route_window),
            "threshold": float(args.keypose_route_threshold),
            "min_step": int(args.keypose_route_min_step),
            "horizon": int(args.keypose_route_horizon),
            "cooldown": int(args.keypose_route_cooldown),
            "max_triggers": int(args.keypose_route_max_triggers),
            "limit_scale": float(args.keypose_route_limit_scale),
            "action_scale": float(args.keypose_route_action_scale),
            "progress_max_advance": float(args.keypose_route_progress_max_advance),
        }
        self.keypose_route_tasks = frozenset(
            set(self.keypose_route_tasks) | set(task_keypose_checkpoints)
        )
        if args.keypose_route_checkpoint is not None:
            keypose = load_torch(args.keypose_route_checkpoint)
            keypose_schema = keypose.get("schema")
            if keypose_schema not in {
                "sparseroute-wam.rlbench-keypose-route.v1",
                "sparseroute-wam.rlbench-spatial-keypose-route.v1",
                "sparseroute-wam.rlbench-point-route.v1",
                "sparseroute-wam.rlbench-point-route.v2",
                "sparseroute-wam.rlbench-point-route.v3",
                "sparseroute-wam.rlbench-point-route.v4",
            }:
                raise ValueError("unsupported RLBench keypose-route checkpoint")
            if (
                keypose.get("source_split") != "train"
                or keypose.get("validation_data_used") is not False
                or keypose.get("test_data_used") is not False
            ):
                raise ValueError("keypose route must be fitted without validation/test supervision")
            if tuple(keypose.get("tasks", ())) != self.tasks:
                raise ValueError("keypose route/checkpoint task vocabulary mismatch")
            if keypose.get("adapter_checkpoint_sha256") != file_sha256(args.adapter_checkpoint):
                raise ValueError("keypose route/RLBench adapter SHA256 mismatch")
            available = frozenset(keypose.get("enabled_tasks", ()))
            if not legacy_keypose_route_tasks:
                legacy_keypose_route_tasks = available
                self.keypose_route_tasks = frozenset(
                    set(self.keypose_route_tasks) | set(available)
                )
            if not legacy_keypose_route_tasks <= available:
                raise ValueError(
                    "keypose route tasks were not trained: "
                    f"{sorted(legacy_keypose_route_tasks - available)}"
                )
            if keypose_schema in {
                "sparseroute-wam.rlbench-point-route.v1",
                "sparseroute-wam.rlbench-point-route.v2",
                "sparseroute-wam.rlbench-point-route.v3",
                "sparseroute-wam.rlbench-point-route.v4",
            }:
                self.point_route_state_dim = int(keypose["state_dim"])
                if self.point_route_state_dim not in {8, 9}:
                    raise ValueError("PointRoute runtime supports state_dim 8 or 9")
                if self.point_route_state_dim == 9:
                    references = keypose.get("task_reference_steps")
                    if not isinstance(references, dict) or set(references) != set(available):
                        raise ValueError("progress-conditioned PointRoute requires enabled-task reference steps")
                    if min(float(value) for value in references.values()) <= 0.0:
                        raise ValueError("PointRoute task reference steps must be positive")
                    self.point_route_task_reference_steps = {
                        str(task): float(value) for task, value in references.items()
                    }
                self.keypose_gripper_steps = int(keypose.get("gripper_steps", 1))
                self.keypose_route = RLBenchPointRoute(
                    state_dim=self.point_route_state_dim, tasks=len(self.tasks), rank=int(keypose["rank"]),
                    point_width=int(keypose["point_width"]),
                    queries=int(keypose["queries"]),
                    gripper_steps=self.keypose_gripper_steps,
                    contact_anchor=bool(keypose.get("contact_anchor", False)),
                    completion_anchor=bool(keypose.get("completion_anchor", False)),
                    world_context_dim=int(keypose.get("world_context_dim", 0)),
                ).to(self.device)
                if self.keypose_route.world_context_dim not in {0, self.model.hidden}:
                    raise ValueError("PointRoute frozen WAM context width mismatch")
                self.point_route_world_context_kind = str(
                    keypose.get("world_context_kind", "context")
                )
                if self.point_route_world_context_kind not in {
                    "context", "anchor_dynamics_mean"
                }:
                    raise ValueError("unsupported frozen WAM point-route feature")
                self.point_route_grid_size = int(keypose["point_grid_size"])
                if args.point_route_grid_size_override:
                    self.point_route_grid_size = int(args.point_route_grid_size_override)
                    print("[eiwam-rlbench] diagnostic PointRoute grid override "
                          f"trained={keypose['point_grid_size']} "
                          f"inference={self.point_route_grid_size}", flush=True)
                self.keypose_route_kind = "point"
                if keypose_schema == "sparseroute-wam.rlbench-point-route.v4":
                    if self.point_route_state_dim != 9:
                        raise ValueError("observation-grounded progress requires state_dim=9")
                    config = keypose.get("progress_estimator_config")
                    state = keypose.get("progress_estimator")
                    if not isinstance(config, dict) or not isinstance(state, dict):
                        raise ValueError("PointRoute-v4 is missing its progress estimator")
                    if int(config.get("state_dim", -1)) != 8:
                        raise ValueError("observation-progress estimator must consume 8-D state")
                    self.keypose_observation_progress = RLBenchObservationProgress(
                        state_dim=8,
                        tasks=len(self.tasks),
                        rank=int(config["rank"]),
                        point_width=int(config["point_width"]),
                        queries=int(config["queries"]),
                    ).to(self.device)
                    self.keypose_observation_progress.load_state_dict(state, strict=True)
                    self.keypose_observation_progress.eval()
            elif keypose_schema == "sparseroute-wam.rlbench-spatial-keypose-route.v1":
                expected = (
                    self.model.backbone.context_frames,
                    self.spatial_grid_size,
                    int(checkpoint["ei_config"]["rlbench_state_dim"]),
                )
                observed = (
                    int(keypose["context_frames"]),
                    int(keypose["spatial_grid_size"]),
                    int(keypose["state_dim"]),
                )
                if observed != expected:
                    raise ValueError(
                        f"spatial keypose dimensions {observed} != adapter {expected}"
                    )
                self.keypose_route = RLBenchSpatialKeyposeRoute(
                    context_frames=observed[0], grid_size=observed[1],
                    state_dim=observed[2], tasks=len(self.tasks),
                    rank=int(keypose["rank"]),
                ).to(self.device)
                self.keypose_route_kind = "spatial"
            else:
                self.keypose_route = RLBenchKeyposeRoute(
                    int(keypose["hidden"]), len(self.tasks), int(keypose["rank"])
                ).to(self.device)
                self.keypose_route_kind = "pooled"
            self.keypose_route.load_state_dict(keypose["route"], strict=True)
            self.keypose_route.eval()
            self.keypose_target_mean = np.asarray(keypose["target_mean"], dtype=np.float32)
            self.keypose_target_std = np.asarray(keypose["target_std"], dtype=np.float32)
            self.keypose_target_abs_q995 = np.asarray(
                keypose["target_abs_q995"], dtype=np.float32
            )
            self.default_keypose_route_bundle = {
                "route": self.keypose_route,
                "kind": self.keypose_route_kind,
                "observation_progress": self.keypose_observation_progress,
                "target_mean": self.keypose_target_mean,
                "target_std": self.keypose_target_std,
                "target_abs_q995": self.keypose_target_abs_q995,
                "gripper_steps": self.keypose_gripper_steps,
                "state_dim": self.point_route_state_dim,
                "reference_steps": self.point_route_task_reference_steps,
                "grid_size": getattr(self, "point_route_grid_size", None),
                "world_context_kind": getattr(
                    self, "point_route_world_context_kind", "context"
                ),
            }
        elif self.keypose_route_tasks and not task_keypose_checkpoints:
            raise ValueError("keypose route tasks require --keypose-route-checkpoint")
        for task, checkpoint_path in task_keypose_checkpoints.items():
            self.keypose_route_bundle_by_task[task] = load_task_point_route_bundle(
                checkpoint_path,
                args.adapter_checkpoint,
                self.tasks,
                task,
                self.device,
            )
            print(
                "[eiwam-rlbench] task-isolated train-only keypose route active "
                f"task={task} checkpoint={checkpoint_path}",
                flush=True,
            )
        unknown_keypose_tasks = self.keypose_route_tasks - set(self.tasks)
        if unknown_keypose_tasks:
            raise ValueError(
                f"keypose tasks are absent from checkpoint vocabulary: {sorted(unknown_keypose_tasks)}"
            )
        self.action_branch_gate_logits = None
        if args.learned_action_branch_gate_checkpoint is not None:
            if (args.keypose_route_checkpoint is None or task_keypose_checkpoints
                    or args.keypose_route_tasks or self.keypose_route_kind != "point"):
                raise ValueError(
                    "learned action gate requires one PointRoute checkpoint "
                    "without manual task route lists"
                )
            branch_gate = load_torch(args.learned_action_branch_gate_checkpoint)
            if (branch_gate.get("schema") !=
                    "sparseroute-wam.rlbench-learned-action-branch-gate.v1"
                    or branch_gate.get("source_split") != "train"
                    or branch_gate.get("official_validation_used") is not False
                    or branch_gate.get("sealed_test_used") is not False
                    or list(branch_gate.get("tasks", [])) != list(self.tasks)
                    or branch_gate.get("adapter_sha256") !=
                    file_sha256(args.adapter_checkpoint)
                    or branch_gate.get("point_route_sha256") !=
                    file_sha256(args.keypose_route_checkpoint)):
                raise ValueError("learned action gate has invalid train-only provenance")
            gate_logits = np.asarray(branch_gate["route_logit_by_task"], np.float32)
            if (gate_logits.shape != (len(self.tasks),)
                    or not np.isfinite(gate_logits).all()):
                raise ValueError("learned action gate logits are invalid")
            for task, logit in zip(self.tasks, gate_logits):
                if logit > 0 and task not in self.keypose_route_tasks:
                    raise ValueError(f"gate activates an untrained PointRoute task: {task}")
            self.action_branch_gate_logits = gate_logits
        if args.keypose_route_window < 2:
            raise ValueError("keypose-route window must be at least two")
        if min(args.keypose_route_min_step, args.keypose_route_horizon) < 1:
            raise ValueError("keypose-route min-step and horizon must be positive")
        if args.keypose_route_cooldown < 0 or args.keypose_route_threshold < 0.0:
            raise ValueError("keypose-route cooldown/threshold cannot be negative")
        if args.keypose_route_max_triggers < 0:
            raise ValueError("keypose-route max triggers cannot be negative")
        if args.keypose_route_limit_scale <= 0.0:
            raise ValueError("keypose-route limit scale must be positive")
        if args.keypose_route_action_scale <= 0.0:
            raise ValueError("keypose-route action scale must be positive")
        if args.keypose_route_progress_max_advance <= 0.0:
            raise ValueError("keypose-route progress max advance must be positive")
        if args.trajectory_route_observation_progress_max_advance <= 0.0:
            raise ValueError(
                "trajectory-route observation progress max advance must be positive"
            )
        if args.trajectory_route_observation_progress_slack_frames < 0:
            raise ValueError(
                "trajectory-route observation progress slack cannot be negative"
            )
        if args.trajectory_route_observation_progress_stall_window < 1:
            raise ValueError(
                "trajectory-route observation progress stall window must be positive"
            )
        if args.trajectory_route_observation_progress_cursor_stall_window < 1:
            raise ValueError(
                "trajectory-route observation progress cursor-stall window must be positive"
            )
        if args.trajectory_route_observation_progress_stall_min_step < 0:
            raise ValueError(
                "trajectory-route observation progress stall minimum step cannot be negative"
            )
        if args.trajectory_route_observation_progress_stall_min_delta < 0.0:
            raise ValueError(
                "trajectory-route observation progress stall delta cannot be negative"
            )
        if not 0.0 <= (
            args.trajectory_route_observation_progress_incomplete_threshold
        ) <= 1.0:
            raise ValueError(
                "trajectory-route observation incomplete threshold must be in [0, 1]"
            )
        task_progress_checkpoints = parse_task_checkpoint_specs(
            args.trajectory_route_observation_progress_task_checkpoint
        )
        task_incomplete_thresholds = parse_task_float_specs(
            args.trajectory_route_observation_progress_task_incomplete_threshold,
            label="task observation incomplete threshold",
            lower=0.0,
            upper=1.0,
        )
        task_stall_min_steps = parse_task_int_specs(
            args.trajectory_route_observation_progress_task_stall_min_step,
            label="task observation stall minimum step",
            lower=0,
        )
        if (
            args.trajectory_route_observation_progress_anchor
            or args.trajectory_route_observation_progress_stall_recovery
            or args.trajectory_route_observation_progress_cursor_stall_recovery
        ) and (
            args.trajectory_route_observation_progress_checkpoint is None
            and not task_progress_checkpoints
        ):
            raise ValueError(
                "trajectory observation-progress behavior requires its checkpoint"
            )
        if (
            args.trajectory_route_visual_outcome_recovery
            and args.trajectory_route_visual_outcome_checkpoint is None
        ):
            raise ValueError(
                "trajectory visual-outcome recovery requires its checkpoint"
            )
        if not 0.0 <= args.trajectory_route_visual_outcome_threshold <= 1.0:
            raise ValueError(
                "trajectory visual-outcome threshold must be in [0, 1]"
            )
        if args.trajectory_route_visual_outcome_terminal_dwell < 1:
            raise ValueError(
                "trajectory visual-outcome terminal dwell must be positive"
            )
        if args.trajectory_route_visual_outcome_confirmations < 1:
            raise ValueError(
                "trajectory visual-outcome confirmations must be positive"
            )
        if args.trajectory_route_visual_outcome_max_current_replays < 0:
            raise ValueError(
                "trajectory visual-outcome maximum current replays cannot be negative"
            )
        if args.trajectory_route_terminal_feature_capture_stride < 1:
            raise ValueError(
                "trajectory terminal-feature capture stride must be positive"
            )
        if not 0.0 <= args.trajectory_route_wam_residual_weight <= 1.0:
            raise ValueError("trajectory-route WAM residual weight must be in [0, 1]")
        self.trajectory_route_tasks = frozenset(args.trajectory_route_tasks)
        unknown_trajectory_tasks = self.trajectory_route_tasks - set(self.tasks)
        if unknown_trajectory_tasks:
            raise ValueError(
                "trajectory-route tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_trajectory_tasks)}"
            )
        self.trajectory_route_wam_residual_tasks = frozenset(
            args.trajectory_route_wam_residual_tasks
        )
        unknown_wam_residual_tasks = (
            self.trajectory_route_wam_residual_tasks - self.trajectory_route_tasks
        )
        if unknown_wam_residual_tasks:
            raise ValueError(
                "trajectory-route WAM residual tasks are absent from trajectory routes: "
                f"{sorted(unknown_wam_residual_tasks)}"
            )
        if (
            args.trajectory_route_wam_residual_weight > 0.0
            and not self.trajectory_route_wam_residual_tasks
        ):
            raise ValueError(
                "positive trajectory-route WAM residual weight requires an explicit task subset"
            )
        requested_progress_tasks = frozenset(
            args.trajectory_route_observation_progress_tasks
            or self.trajectory_route_tasks
        )
        unknown_progress_tasks = requested_progress_tasks - self.trajectory_route_tasks
        if unknown_progress_tasks:
            raise ValueError(
                "observation-progress tasks are absent from trajectory routes: "
                f"{sorted(unknown_progress_tasks)}"
            )
        unknown_task_progress = (
            set(task_progress_checkpoints) - self.trajectory_route_tasks
        )
        if unknown_task_progress:
            raise ValueError(
                "task progress checkpoints are absent from trajectory routes: "
                f"{sorted(unknown_task_progress)}"
            )
        unknown_task_incomplete_thresholds = (
            set(task_incomplete_thresholds) - self.trajectory_route_tasks
        )
        if unknown_task_incomplete_thresholds:
            raise ValueError(
                "task observation incomplete thresholds are absent from "
                "trajectory routes: "
                f"{sorted(unknown_task_incomplete_thresholds)}"
            )
        self.trajectory_route_observation_progress_incomplete_threshold_by_task = (
            task_incomplete_thresholds
        )
        unknown_task_stall_min_steps = (
            set(task_stall_min_steps) - self.trajectory_route_tasks
        )
        if unknown_task_stall_min_steps:
            raise ValueError(
                "task observation stall minimum steps are absent from "
                "trajectory routes: "
                f"{sorted(unknown_task_stall_min_steps)}"
            )
        self.trajectory_route_observation_progress_stall_min_step_by_task = (
            task_stall_min_steps
        )
        for label, tasks in (
            ("anchor", args.trajectory_route_observation_progress_anchor_tasks),
            ("stall recovery", args.trajectory_route_observation_progress_stall_recovery_tasks),
            (
                "cursor-stall recovery",
                args.trajectory_route_observation_progress_cursor_stall_recovery_tasks,
            ),
        ):
            unknown = set(tasks) - self.trajectory_route_tasks
            if unknown:
                raise ValueError(
                    f"observation-progress {label} tasks are absent from trajectory routes: "
                    f"{sorted(unknown)}"
                )
        self.trajectory_route_observation_progress = None
        self.trajectory_route_observation_progress_tasks = frozenset()
        self.trajectory_route_observation_progress_grid_size = None
        self.trajectory_route_observation_progress_by_task = {}
        self.trajectory_route_observation_progress_grid_size_by_task = {}
        if args.trajectory_route_observation_progress_checkpoint is not None:
            progress_checkpoint = load_torch(
                args.trajectory_route_observation_progress_checkpoint
            )
            if progress_checkpoint.get("schema") != (
                "sparseroute-wam.rlbench-point-route.v4"
            ):
                raise ValueError(
                    "trajectory-route observation progress requires PointRoute-v4"
                )
            if (
                progress_checkpoint.get("source_split") != "train"
                or progress_checkpoint.get("validation_data_used") is not False
                or progress_checkpoint.get("test_data_used") is not False
                or progress_checkpoint.get("progress_train_episode_range") != [0, 63]
                or progress_checkpoint.get("progress_selection_episode_range") != [64, 71]
            ):
                raise ValueError(
                    "trajectory-route observation progress violates the nested "
                    "train-only 0-63/64-71 protocol"
                )
            if tuple(progress_checkpoint.get("tasks", ())) != self.tasks:
                raise ValueError(
                    "trajectory-route observation-progress task vocabulary mismatch"
                )
            if progress_checkpoint.get("adapter_checkpoint_sha256") != file_sha256(
                args.adapter_checkpoint
            ):
                raise ValueError(
                    "trajectory-route observation-progress/RLBench adapter SHA256 mismatch"
                )
            progress_available = frozenset(
                progress_checkpoint.get("enabled_tasks", ())
            )
            self.trajectory_route_observation_progress_tasks = (
                self.trajectory_route_tasks
                & progress_available
                & requested_progress_tasks
            )
            if not self.trajectory_route_observation_progress_tasks:
                raise ValueError(
                    "observation-progress checkpoint covers no enabled trajectory task"
                )
            progress_config = progress_checkpoint.get("progress_estimator_config")
            progress_state = progress_checkpoint.get("progress_estimator")
            if not isinstance(progress_config, dict) or not isinstance(
                progress_state, dict
            ):
                raise ValueError(
                    "trajectory-route PointRoute-v4 is missing its progress estimator"
                )
            if int(progress_config.get("state_dim", -1)) != 8:
                raise ValueError(
                    "trajectory-route observation-progress estimator must consume 8-D state"
                )
            self.trajectory_route_observation_progress_grid_size = int(
                progress_checkpoint["point_grid_size"]
            )
            if (
                self.trajectory_route_observation_progress_grid_size
                != args.trajectory_route_grid_size
            ):
                raise ValueError(
                    "trajectory-route observation-progress/trajectory grid mismatch"
                )
            self.trajectory_route_observation_progress = RLBenchObservationProgress(
                state_dim=8,
                tasks=len(self.tasks),
                rank=int(progress_config["rank"]),
                point_width=int(progress_config["point_width"]),
                queries=int(progress_config["queries"]),
            ).to(self.device)
            self.trajectory_route_observation_progress.load_state_dict(
                progress_state, strict=True
            )
            self.trajectory_route_observation_progress.eval()
            for task in self.trajectory_route_observation_progress_tasks:
                self.trajectory_route_observation_progress_by_task[task] = (
                    self.trajectory_route_observation_progress
                )
                self.trajectory_route_observation_progress_grid_size_by_task[task] = (
                    self.trajectory_route_observation_progress_grid_size
                )
            print(
                "[eiwam-rlbench] nested-train-only trajectory observation "
                f"progress active tasks="
                f"{sorted(self.trajectory_route_observation_progress_tasks)}",
                flush=True,
            )
        for task, checkpoint_path in task_progress_checkpoints.items():
            progress_checkpoint = load_torch(checkpoint_path)
            if progress_checkpoint.get("schema") != (
                "sparseroute-wam.rlbench-point-route.v4"
            ):
                raise ValueError(
                    "task-routed observation progress requires PointRoute-v4"
                )
            if (
                progress_checkpoint.get("source_split") != "train"
                or progress_checkpoint.get("validation_data_used") is not False
                or progress_checkpoint.get("test_data_used") is not False
                or progress_checkpoint.get("progress_train_episode_range") != [0, 63]
                or progress_checkpoint.get("progress_selection_episode_range") != [64, 71]
            ):
                raise ValueError(
                    "task-routed observation progress violates the nested "
                    "train-only 0-63/64-71 protocol"
                )
            if tuple(progress_checkpoint.get("tasks", ())) != self.tasks:
                raise ValueError(
                    "task-routed observation-progress task vocabulary mismatch"
                )
            if progress_checkpoint.get("adapter_checkpoint_sha256") != file_sha256(
                args.adapter_checkpoint
            ):
                raise ValueError(
                    "task-routed observation-progress/RLBench adapter SHA256 mismatch"
                )
            if task not in frozenset(progress_checkpoint.get("enabled_tasks", ())):
                raise ValueError(
                    f"task-routed observation-progress checkpoint does not enable {task}"
                )
            progress_config = progress_checkpoint.get("progress_estimator_config")
            progress_state = progress_checkpoint.get("progress_estimator")
            if not isinstance(progress_config, dict) or not isinstance(
                progress_state, dict
            ):
                raise ValueError(
                    "task-routed PointRoute-v4 is missing its progress estimator"
                )
            if int(progress_config.get("state_dim", -1)) != 8:
                raise ValueError(
                    "task-routed observation-progress estimator must consume 8-D state"
                )
            grid_size = int(progress_checkpoint["point_grid_size"])
            if grid_size != args.trajectory_route_grid_size:
                raise ValueError(
                    "task-routed observation-progress/trajectory grid mismatch"
                )
            estimator = RLBenchObservationProgress(
                state_dim=8,
                tasks=len(self.tasks),
                rank=int(progress_config["rank"]),
                point_width=int(progress_config["point_width"]),
                queries=int(progress_config["queries"]),
            ).to(self.device)
            estimator.load_state_dict(progress_state, strict=True)
            estimator.eval()
            self.trajectory_route_observation_progress_by_task[task] = estimator
            self.trajectory_route_observation_progress_grid_size_by_task[task] = (
                grid_size
            )
            self.trajectory_route_observation_progress_tasks = frozenset(
                set(self.trajectory_route_observation_progress_tasks) | {task}
            )
            print(
                "[eiwam-rlbench] task-routed nested-train-only trajectory "
                f"observation progress active task={task} checkpoint={checkpoint_path}",
                flush=True,
            )
        self.trajectory_route_visual_outcome = None
        self.trajectory_route_visual_outcome_tasks = frozenset()
        self.trajectory_route_visual_outcome_grid_size = None
        self.trajectory_route_visual_outcome_thresholds = {}
        if args.trajectory_route_visual_outcome_checkpoint is not None:
            outcome_checkpoint = load_torch(
                args.trajectory_route_visual_outcome_checkpoint
            )
            outcome_schema = outcome_checkpoint.get("schema")
            if outcome_schema not in {
                "sparseroute-wam.rlbench-visual-outcome.v1",
                "sparseroute-wam.rlbench-visual-outcome.v2",
            }:
                raise ValueError(
                    "unsupported trajectory visual-outcome checkpoint"
                )
            if (
                outcome_checkpoint.get("validation_data_used") is not False
                or outcome_checkpoint.get("test_data_used") is not False
                or outcome_checkpoint.get("train_episode_range") != [0, 63]
                or outcome_checkpoint.get("selection_episode_range") != [64, 71]
                or outcome_checkpoint.get("visual_only") is not True
            ):
                raise ValueError(
                    "trajectory visual outcome violates the nested train-only "
                    "0-63/64-71 protocol"
                )
            if (
                outcome_schema == "sparseroute-wam.rlbench-visual-outcome.v1"
                and outcome_checkpoint.get("source_split") != "train"
            ):
                raise ValueError("Phase517 visual outcome must be train-only")
            if outcome_schema == "sparseroute-wam.rlbench-visual-outcome.v2":
                if (
                    outcome_checkpoint.get("source_split")
                    != "train_and_development_calibration"
                    or outcome_checkpoint.get("hard_negative_train_seeds")
                    != [730072, 730073, 730074]
                    or outcome_checkpoint.get("hard_negative_selection_seeds")
                    != [730075]
                    or outcome_checkpoint.get("heldout_development_gate_seeds")
                    != [730076, 730077, 730078, 730079]
                ):
                    raise ValueError(
                        "Phase520 visual outcome violates the fixed 72-74/75/76-79 "
                        "development calibration protocol"
                    )
            if tuple(outcome_checkpoint.get("tasks", ())) != self.tasks:
                raise ValueError(
                    "trajectory visual-outcome task vocabulary mismatch"
                )
            if outcome_checkpoint.get("adapter_checkpoint_sha256") != file_sha256(
                args.adapter_checkpoint
            ):
                raise ValueError(
                    "trajectory visual-outcome/RLBench adapter SHA256 mismatch"
                )
            outcome_available = frozenset(
                outcome_checkpoint.get("enabled_tasks", ())
            )
            self.trajectory_route_visual_outcome_tasks = (
                self.trajectory_route_tasks & outcome_available
            )
            if not self.trajectory_route_visual_outcome_tasks:
                raise ValueError(
                    "visual-outcome checkpoint covers no enabled trajectory task"
                )
            outcome_config = outcome_checkpoint.get("config")
            outcome_state = outcome_checkpoint.get("outcome_estimator")
            if not isinstance(outcome_config, dict) or not isinstance(
                outcome_state, dict
            ):
                raise ValueError(
                    "trajectory visual-outcome checkpoint is missing its estimator"
                )
            if int(outcome_config.get("state_dim", -1)) != 8:
                raise ValueError(
                    "trajectory visual-outcome estimator must consume zeroed 8-D state"
                )
            self.trajectory_route_visual_outcome_grid_size = int(
                outcome_checkpoint["grid_size"]
            )
            if (
                self.trajectory_route_visual_outcome_grid_size
                != args.trajectory_route_grid_size
            ):
                raise ValueError(
                    "trajectory visual-outcome/trajectory grid mismatch"
                )
            self.trajectory_route_visual_outcome = RLBenchObservationProgress(
                state_dim=8,
                tasks=len(self.tasks),
                rank=int(outcome_config["rank"]),
                point_width=int(outcome_config["point_width"]),
                queries=int(outcome_config["queries"]),
            ).to(self.device)
            self.trajectory_route_visual_outcome.load_state_dict(
                outcome_state, strict=True
            )
            self.trajectory_route_visual_outcome.eval()
            if args.trajectory_route_visual_outcome_use_checkpoint_thresholds:
                stored_thresholds = outcome_checkpoint.get("outcome_thresholds")
                if not isinstance(stored_thresholds, dict):
                    raise ValueError(
                        "visual-outcome checkpoint has no calibrated task thresholds"
                    )
                missing_thresholds = (
                    self.trajectory_route_visual_outcome_tasks
                    - set(stored_thresholds)
                )
                if missing_thresholds:
                    raise ValueError(
                        "visual-outcome checkpoint misses thresholds for "
                        f"{sorted(missing_thresholds)}"
                    )
                self.trajectory_route_visual_outcome_thresholds = {
                    task: float(stored_thresholds[task])
                    for task in self.trajectory_route_visual_outcome_tasks
                }
            print(
                "[eiwam-rlbench] nested-train-only visual outcome active "
                f"tasks={sorted(self.trajectory_route_visual_outcome_tasks)}",
                flush=True,
            )
        route_metric_projection = None
        route_metric_task_log_scales = None
        route_metric_blend_alpha = 0.0
        route_metric_task_projections = None
        route_metric_blend_alpha_by_task = None
        route_outcome_model = None
        if args.trajectory_route_metric_checkpoint is not None:
            metric = load_torch(args.trajectory_route_metric_checkpoint)
            schema = metric.get("schema")
            if schema not in {
                "sparseroute-wam.rlbench-train-only-sparse-route-metric.v2",
                "sparseroute-wam.rlbench-strict64-sparse-route-metric.v3",
                "sparseroute-wam.rlbench-strict64-costaware-sparse-route-metric.v4",
                "sparseroute-wam.rlbench-strict64-composed-costaware-route-metric.v5",
            }:
                raise ValueError("unsupported RLBench train-only route metric")
            contract = metric.get("contract", {})
            if schema.endswith("metric.v2"):
                contract_valid = (
                    contract.get("demonstration_episode_indices") == [0, 79]
                    and contract.get("validation_used") is False
                    and contract.get("trainheldout_used") is False
                    and contract.get("sealed_test_used") is False
                )
                expected_ceiling = 79
            else:
                contract_valid = (
                    contract.get("optimization_episode_indices") == [0, 63]
                    and contract.get("offline_selection_episode_indices") == [64, 71]
                    and contract.get("development_used") is False
                    and contract.get("validation_used") is False
                    and contract.get("sealed_test_used") is False
                )
                expected_ceiling = 63
            if not contract_valid:
                raise ValueError("route metric violates the fixed train-only protocol")
            config = metric.get("config", {})
            metric_tasks = tuple(config.get("tasks", ()))
            if not self.trajectory_route_tasks <= set(metric_tasks):
                raise ValueError("route metric does not cover every enabled route task")
            if int(config.get("grid_size", -1)) != args.trajectory_route_grid_size:
                raise ValueError("route metric/trajectory grid-size mismatch")
            if args.trajectory_route_max_train_episode_index != expected_ceiling:
                raise ValueError(
                    "train-only route metric requires episode ceiling "
                    f"{expected_ceiling}"
                )
            state = metric.get("model", {})
            if schema.endswith("metric.v4") or schema.endswith("metric.v5"):
                shared = state.get("shared.weight")
                shared_bank = state.get("shared_bank")
                task_a = state.get("task_a")
                task_b = state.get("task_b")
                alphas = config.get("selected_blend_alpha_by_task", {})
                composed = schema.endswith("metric.v5")
                if (
                    task_a is None
                    or task_b is None
                    or (composed and shared_bank is None)
                    or (not composed and shared is None)
                ):
                    raise ValueError("cost-aware route metric is missing learned parameters")
                output_dim = shared_bank.shape[1] if composed else shared.shape[0]
                input_dim = shared_bank.shape[2] if composed else shared.shape[1]
                if (
                    task_a.ndim != 3
                    or task_b.ndim != 3
                    or len(task_a) != len(metric_tasks)
                    or len(task_b) != len(metric_tasks)
                    or task_a.shape[1] != output_dim
                    or task_b.shape[2] != input_dim
                    or task_a.shape[2] != task_b.shape[1]
                ):
                    raise ValueError("cost-aware route metric parameter shapes are invalid")
                shared_seeds = tuple(config.get("shared_seeds", ()))
                shared_seed_by_task = config.get("selected_shared_seed_by_task", {})
                if composed and (
                    shared_bank.ndim != 3
                    or len(shared_bank) != len(shared_seeds)
                    or not self.trajectory_route_tasks <= set(shared_seed_by_task)
                    or any(
                        shared_seed_by_task[task] not in shared_seeds
                        for task in self.trajectory_route_tasks
                    )
                ):
                    raise ValueError("composed route metric shared-bank routing is invalid")
                if not self.trajectory_route_tasks <= set(alphas):
                    raise ValueError("cost-aware route metric misses task blend weights")
                if any(
                    not np.isfinite(float(alphas[task]))
                    or not 0.0 <= float(alphas[task]) <= 1.0
                    for task in self.trajectory_route_tasks
                ):
                    raise ValueError("cost-aware route metric alphas must be in [0, 1]")
                enabled_alphas = {
                    task: float(alphas[task])
                    for task in sorted(self.trajectory_route_tasks)
                    if float(alphas[task]) > 0.0
                }
                route_metric_task_projections = {}
                for task in enabled_alphas:
                    index = metric_tasks.index(task)
                    task_shared = (
                        shared_bank[shared_seeds.index(shared_seed_by_task[task])]
                        if composed
                        else shared
                    )
                    effective = task_shared + task_a[index] @ task_b[index]
                    route_metric_task_projections[task] = (
                        effective.detach().cpu().numpy()
                    )
                route_metric_blend_alpha_by_task = enabled_alphas
                print(
                    "[eiwam-rlbench] strict64 cost-aware task-isolated route metric "
                    f"composed={composed} "
                    f"active={enabled_alphas} fallback_raw="
                    f"{sorted(self.trajectory_route_tasks - set(enabled_alphas))}",
                    flush=True,
                )
            else:
                route_metric_blend_alpha = float(
                    config.get("selected_blend_alpha", -1.0)
                )
                projection = state.get("projection.weight")
                log_scales = state.get("task_log_scale.weight")
                if projection is None or log_scales is None:
                    raise ValueError("route metric checkpoint is missing learned parameters")
                route_metric_projection = projection.detach().cpu().numpy()
                log_scales = log_scales.detach().cpu().numpy()
                if len(metric_tasks) != len(log_scales):
                    raise ValueError("route metric task vocabulary/scale mismatch")
                route_metric_task_log_scales = {
                    task: log_scales[metric_tasks.index(task)]
                    for task in sorted(self.trajectory_route_tasks)
                }
                print(
                    "[eiwam-rlbench] train-only blended route metric active "
                    f"alpha={route_metric_blend_alpha:.2f} "
                    f"tasks={sorted(self.trajectory_route_tasks)}",
                    flush=True,
                )
        if args.trajectory_route_outcome_checkpoint is not None:
            outcome = load_torch(args.trajectory_route_outcome_checkpoint)
            if outcome.get("schema") != (
                "sparseroute-wam.rlbench-selection-route-outcome-linear.v1"
            ):
                raise ValueError("unsupported RLBench route-outcome scorer")
            contract = outcome.get("contract", {})
            if not (
                contract.get("optimization_route_episode_indices") == [0, 63]
                and contract.get("closed_loop_selection_episode_indices") == [64, 71]
                and contract.get("official_validation_used") is False
                and contract.get("sealed_test_used") is False
                and contract.get("policy_privileged_state_used") is False
                and contract.get("shared_53m_body_frozen") is True
                and args.trajectory_route_max_train_episode_index == 63
            ):
                raise ValueError("route-outcome scorer violates the fixed protocol")
            route_outcome_model = {
                key: (
                    value.detach().cpu().numpy()
                    if torch.is_tensor(value)
                    else value
                )
                for key, value in outcome.items()
                if key in {
                    "task", "feature_mean", "feature_std", "weight", "bias",
                    "visual_mean", "visual_components", "selected_blend_alpha",
                    "grid_size",
                }
            }
            if str(route_outcome_model.get("task")) not in self.trajectory_route_tasks:
                raise ValueError("route-outcome task is not enabled")
            print(
                "[eiwam-rlbench] selection-only route-outcome scorer active "
                f"task={route_outcome_model['task']} "
                f"alpha={float(route_outcome_model['selected_blend_alpha']):.2f}",
                flush=True,
            )
        self.toilet_grasp_ridges: dict[str, ToiletGraspRidge] = {}
        self.toilet_grasp_ridge_tasks = frozenset(
            args.trajectory_route_toilet_grasp_ridge_tasks
        )
        if args.trajectory_route_toilet_grasp_ridge is not None:
            if not self.toilet_grasp_ridge_tasks:
                raise ValueError("toilet grasp ridge requires at least one task")
            if not self.toilet_grasp_ridge_tasks <= set(self.trajectory_route_tasks):
                raise ValueError("toilet grasp-ridge task is not enabled for routing")
            if not self.toilet_grasp_ridge_tasks <= {
                "toilet_seat_up", "toilet_seat_down",
                "take_umbrella_out_of_umbrella_stand",
            }:
                raise ValueError("RGB-D grasp ridge task is not supported")
            if not 0.0 < args.trajectory_route_toilet_grasp_ridge_max_shift <= 0.10:
                raise ValueError("toilet grasp ridge maximum shift must be in (0, 0.10]")
            ridge = ToiletGraspRidge(args.trajectory_route_toilet_grasp_ridge)
            for task in self.toilet_grasp_ridge_tasks:
                self.toilet_grasp_ridges[task] = ridge
        for item in args.trajectory_route_toilet_grasp_ridge_task_checkpoint:
            task, separator, ridge_checkpoint = str(item).partition("=")
            if not separator or not task or not ridge_checkpoint:
                raise ValueError(
                    "toilet grasp-ridge task checkpoint must be TASK=PATH"
                )
            if task not in self.trajectory_route_tasks:
                raise ValueError(
                    f"toilet grasp-ridge task is not enabled for routing: {task}"
                )
            if task not in {"toilet_seat_up", "toilet_seat_down"}:
                raise ValueError(
                    f"task-specific toilet grasp ridge is unsupported: {task}"
                )
            self.toilet_grasp_ridges[task] = ToiletGraspRidge(
                Path(ridge_checkpoint)
            )
        self.open_fridge_grasp_ridge = None
        if args.trajectory_route_open_fridge_grasp_ridge is not None:
            if "open_fridge" not in self.trajectory_route_tasks:
                raise ValueError(
                    "OpenFridge grasp ridge requires the OpenFridge trajectory route"
                )
            if not 0.0 < args.trajectory_route_open_fridge_grasp_ridge_max_shift <= 0.25:
                raise ValueError(
                    "OpenFridge grasp ridge maximum shift must be in (0, 0.25]"
                )
            if not 0.0 <= args.trajectory_route_open_fridge_grasp_ridge_max_apply_norm <= 0.10:
                raise ValueError(
                    "OpenFridge grasp ridge maximum apply norm must be in [0, 0.10]"
                )
            if not 0.0 <= args.trajectory_route_open_fridge_grasp_ridge_fusion_override <= 1.0:
                raise ValueError(
                    "OpenFridge grasp ridge fusion override must be in [0, 1]"
                )
            if args.trajectory_route_open_fridge_grasp_ridge_min_retrieval_distance < 0.0:
                raise ValueError(
                    "OpenFridge grasp ridge minimum retrieval distance must be non-negative"
                )
            self.open_fridge_grasp_ridge = OpenFridgeGraspRidge(
                args.trajectory_route_open_fridge_grasp_ridge
            )
        if args.trajectory_route_open_fridge_visual_tangent_recovery:
            if not 0.0 < args.trajectory_route_open_fridge_visual_tangent_step <= 0.02:
                raise ValueError("OpenFridge visual tangent step must be in (0, 0.02]")
            if not 1 <= args.trajectory_route_open_fridge_visual_tangent_steps <= 64:
                raise ValueError("OpenFridge visual tangent steps must be in [1, 64]")
            if not 0.0 <= args.trajectory_route_open_fridge_visual_tangent_min_progress <= 1.0:
                raise ValueError("OpenFridge visual tangent minimum progress must be in [0, 1]")
        self.trajectory_route = None
        if args.trajectory_route_root is not None:
            if not self.trajectory_route_tasks:
                raise ValueError(
                    "--trajectory-route-root requires at least one trajectory-route task"
                )
            self.trajectory_route = RLBenchTrajectoryRoute(
                args.trajectory_route_root,
                tuple(sorted(self.trajectory_route_tasks)),
                max_train_episode_index=args.trajectory_route_max_train_episode_index,
                grid_size=args.trajectory_route_grid_size,
                plug_endpoint_delta=tuple(args.trajectory_route_plug_endpoint_delta),
                plug_endpoint_rpy_delta=tuple(
                    args.trajectory_route_plug_endpoint_rpy_delta
                ),
                plug_endpoint_robust_residual=(
                    args.trajectory_route_plug_endpoint_robust_residual
                ),
                plug_endpoint_socket_only=(
                    args.trajectory_route_plug_endpoint_socket_only
                ),
                plug_front_keypoint=(
                    args.trajectory_route_plug_front_keypoint
                ),
                plug_front_keypoint_max_correction_m=(
                    args.trajectory_route_plug_front_keypoint_max_correction
                ),
                plug_front_keypoint_scale=(
                    args.trajectory_route_plug_front_keypoint_scale
                ),
                plug_terminal_endpoint_correction=(
                    args.trajectory_route_plug_terminal_endpoint_correction
                ),
                plug_contact_servo=(
                    args.trajectory_route_plug_contact_servo
                ),
                plug_contact_servo_gate=(
                    args.trajectory_route_plug_contact_servo_gate
                ),
                plug_contact_servo_release_gate=(
                    args.trajectory_route_plug_contact_servo_release_gate
                ),
                plug_spatial_geometry=(
                    args.trajectory_route_plug_spatial_geometry
                ),
                plug_post_contact_spatial_geometry=(
                    args.trajectory_route_plug_post_contact_spatial_geometry
                ),
                plug_contact_servo_max_step_m=(
                    args.trajectory_route_plug_contact_servo_max_step
                ),
                plug_contact_servo_max_rotation_rad=(
                    args.trajectory_route_plug_contact_servo_max_rotation
                ),
                plug_contact_servo_rotation_deadband_rad=(
                    args.trajectory_route_plug_contact_servo_rotation_deadband
                ),
                plug_contact_servo_max_total_m=(
                    args.trajectory_route_plug_contact_servo_max_total
                ),
                plug_contact_servo_threshold=(
                    args.trajectory_route_plug_contact_servo_threshold
                ),
                plug_contact_servo_release_threshold=(
                    args.trajectory_route_plug_contact_servo_release_threshold
                ),
                plug_contact_servo_max_steps=(
                    args.trajectory_route_plug_contact_servo_max_steps
                ),
                plug_contact_servo_geometry_weight=(
                    args.trajectory_route_plug_contact_servo_geometry_weight
                ),
                plug_contact_servo_post_contact_geometry_weight=(
                    args.trajectory_route_plug_contact_servo_post_contact_geometry_weight
                ),
                plug_contact_servo_translation_rotation_gate_rad=(
                    args.trajectory_route_plug_contact_servo_translation_rotation_gate
                ),
                plug_contact_servo_alternate=(
                    args.trajectory_route_plug_contact_servo_alternate
                ),
                plug_contact_servo_alternate_max_retrieval_distance=(
                    args.trajectory_route_plug_contact_servo_alternate_max_retrieval_distance
                ),
                plug_contact_servo_release_geometry_min_m=(
                    args.trajectory_route_plug_contact_servo_release_geometry_min
                ),
                plug_contact_servo_release_geometry_max_m=(
                    args.trajectory_route_plug_contact_servo_release_geometry_max
                ),
                plug_contact_servo_geometry_target_m=tuple(
                    args.trajectory_route_plug_contact_servo_geometry_target
                ),
                plug_contact_servo_release_prototype_max_error_m=(
                    args.trajectory_route_plug_contact_servo_release_prototype_max_error
                ),
                plug_contact_servo_release_motion_max_m=(
                    args.trajectory_route_plug_contact_servo_release_motion_max
                ),
                plug_contact_servo_release_rotation_max_rad=(
                    args.trajectory_route_plug_contact_servo_release_rotation_max
                ),
                plug_contact_servo_release_relief_m=(
                    args.trajectory_route_plug_contact_servo_release_relief
                ),
                plug_contact_servo_release_advance_m=(
                    args.trajectory_route_plug_contact_servo_release_advance
                ),
                plug_contact_servo_project_motion_to_endpoint_axis=(
                    args.trajectory_route_plug_contact_servo_project_motion_to_endpoint_axis
                ),
                plug_contact_servo_project_motion_to_route_axis=(
                    args.trajectory_route_plug_contact_servo_project_motion_to_route_axis
                ),
                plug_contact_servo_require_contact_acquisition=(
                    args.trajectory_route_plug_contact_servo_require_contact_acquisition
                ),
                plug_contact_servo_contact_confirm_steps=(
                    args.trajectory_route_plug_contact_servo_contact_confirm_steps
                ),
                plug_contact_servo_post_contact_min_steps=(
                    args.trajectory_route_plug_contact_servo_post_contact_min_steps
                ),
                plug_contact_servo_post_contact_axial_step_m=(
                    args.trajectory_route_plug_contact_servo_post_contact_axial_step
                ),
                plug_contact_servo_post_contact_axial_budget_m=(
                    args.trajectory_route_plug_contact_servo_post_contact_axial_budget
                ),
                plug_contact_servo_post_contact_direction_m=tuple(
                    args.trajectory_route_plug_contact_servo_post_contact_direction
                ),
                plug_contact_servo_post_contact_latched_geometry=(
                    args.trajectory_route_plug_contact_servo_post_contact_latched_geometry
                ),
                plug_contact_servo_release_on_confirm=(
                    args.trajectory_route_plug_contact_servo_release_on_confirm
                ),
                plug_contact_servo_release_on_geometry_only=(
                    args.trajectory_route_plug_contact_servo_release_on_geometry_only
                ),
                plug_terminal_extension_m=(
                    args.trajectory_route_plug_terminal_extension
                ),
                plug_insertion_dwell_steps=(
                    args.trajectory_route_plug_insertion_dwell_steps
                ),
                plug_insertion_position_threshold_m=(
                    args.trajectory_route_plug_insertion_position_threshold
                ),
            plug_insertion_wiggle_m=(
                args.trajectory_route_plug_insertion_wiggle
            ),
            plug_insertion_wiggle_2d=(
                args.trajectory_route_plug_insertion_wiggle_2d
            ),
                plug_contact_margin_route_indices=tuple(
                    args.trajectory_route_plug_contact_margin_route_indices
                ),
                plug_zero_residual_retry=(
                    args.trajectory_route_plug_zero_residual_retry
                ),
                plug_route_rank=args.trajectory_route_plug_route_rank,
                plug_low_distance_rank1_threshold=getattr(
                    args,
                    "trajectory_route_plug_low_distance_rank1_threshold",
                    0.0,
                ),
                unplug_low_distance_rank3_threshold=getattr(
                    args,
                    "trajectory_route_unplug_low_distance_rank3_threshold",
                    0.0,
                ),
                plug_pregrasp_tracking=args.trajectory_route_plug_pregrasp_tracking,
                plug_carry_presence_regrasp=getattr(
                    args, "trajectory_route_plug_carry_presence_regrasp", False
                ),
                plug_grasp_ridge=args.trajectory_route_plug_grasp_ridge,
                plug_grasp_yaw_adapter=(
                    args.trajectory_route_plug_grasp_yaw_adapter
                ),
                plug_terminal_rgbd_diagnostics=getattr(
                    args, "trajectory_route_plug_terminal_rgbd_diagnostics", False
                ),
                plug_terminal_visual_servo=getattr(
                    args, "trajectory_route_plug_terminal_visual_servo", False
                ),
                plug_terminal_fixed_release=getattr(
                    args, "trajectory_route_plug_terminal_fixed_release", False
                ),
                plug_terminal_orientation_servo=getattr(
                    args, "trajectory_route_plug_terminal_orientation_servo", False
                ),
                plug_terminal_frozen_orientation_servo=getattr(
                    args,
                    "trajectory_route_plug_terminal_frozen_orientation_servo",
                    False,
                ),
                plug_terminal_frozen_object_pose_servo=getattr(
                    args,
                    "trajectory_route_plug_terminal_frozen_object_pose_servo",
                    False,
                ),
                plug_terminal_visual_max_total_m=getattr(
                    args, "trajectory_route_plug_terminal_max_total", 0.015
                ),
                plug_terminal_postalign_push=getattr(
                    args, "trajectory_route_plug_terminal_postalign_push", False
                ),
                plug_insertion_search=args.trajectory_route_plug_insertion_search,
                terminal_rewind_after=args.trajectory_route_terminal_rewind_after,
                route_rank=args.trajectory_route_rank,
                alternate_route_after=args.trajectory_route_alternate_after,
                max_route_candidates=args.trajectory_route_max_candidates,
                alternate_route_tasks=tuple(
                    args.trajectory_route_alternate_tasks
                ),
                alternate_route_max_candidates=(
                    args.trajectory_route_alternate_max_candidates
                ),
                terminal_extension_m=args.trajectory_route_terminal_extension,
                terminal_extension_tasks=tuple(
                    args.trajectory_route_terminal_extension_tasks
                ),
                terminal_extension_route_indices=tuple(
                    args.trajectory_route_terminal_extension_route_indices
                ),
                contact_dwells=args.trajectory_route_contact_dwells,
                pick_route_grasp_alignment=(
                    args.trajectory_route_pick_route_grasp_alignment
                ),
                pick_wrist_grasp_alignment=(
                    args.trajectory_route_pick_wrist_grasp_alignment
                ),
                pick_observed_regrasp=(
                    args.trajectory_route_pick_observed_regrasp
                ),
                pick_object_only_route=(
                    args.trajectory_route_pick_object_only_route
                ),
                pick_object_axis_weight_m_per_rad=(
                    args.trajectory_route_pick_object_axis_weight
                ),
                pick_grasp_height_offset_m=(
                    args.trajectory_route_pick_grasp_height_offset
                ),
                pick_final_alignment_max_shift_m=(
                    args.trajectory_route_pick_final_alignment_max_shift
                ),
                umbrella_grasp_alignment=(
                    args.trajectory_route_umbrella_grasp_alignment
                ),
                umbrella_grasp_alignment_tasks=tuple(
                    getattr(
                        args,
                        "trajectory_route_umbrella_grasp_alignment_tasks",
                        (),
                    )
                ),
                put_grasp_yaw_alignment=(
                    args.trajectory_route_put_grasp_yaw_alignment
                ),
                put_body_route_alignment=(
                    args.trajectory_route_put_body_route_alignment
                ),
                put_body_missing_baseline_fallback=(
                    args.trajectory_route_put_body_missing_baseline_fallback
                ),
                put_scene_route_alignment=(
                    args.trajectory_route_put_scene_route_alignment
                ),
                put_geometry_knn_endpoint=(
                    args.trajectory_route_put_geometry_knn_endpoint
                ),
                put_geometry_knn_neighbors=(
                    args.trajectory_route_put_geometry_knn_neighbors
                ),
                put_scene_route_centre_weight=(
                    args.trajectory_route_put_scene_route_centre_weight
                ),
                put_scene_route_axis_weight=(
                    args.trajectory_route_put_scene_route_axis_weight
                ),
                put_scene_route_target_weight=(
                    args.trajectory_route_put_scene_route_target_weight
                ),
                put_body_rank1_translation_threshold_m=(
                    args.trajectory_route_put_body_rank1_translation_threshold
                ),
                put_body_rank2_axis_threshold_rad=(
                    args.trajectory_route_put_body_rank2_axis_threshold
                ),
                put_body_rank2_translation_threshold_m=(
                    args.trajectory_route_put_body_rank2_translation_threshold
                ),
                umbrella_attachment_retry=(
                    args.trajectory_route_umbrella_attachment_retry
                ),
                put_body_attachment_retry=(
                    args.trajectory_route_put_body_attachment_retry
                ),
                put_sparse_pixel_adapter=(
                    args.trajectory_route_put_sparse_pixel_adapter
                ),
                put_sparse_pixel_adapter_tasks=tuple(
                    args.trajectory_route_put_sparse_pixel_adapter_tasks
                ),
                put_endpoint_adapter=(
                    args.trajectory_route_put_endpoint_adapter
                ),
                put_endpoint_max_correction_m=(
                    args.trajectory_route_put_endpoint_max_correction
                ),
                put_endpoint_rank0_only=(
                    args.trajectory_route_put_endpoint_rank0_only
                ),
                put_endpoint_overhead_approach=(
                    args.trajectory_route_put_endpoint_overhead_approach
                ),
                put_endpoint_opposite_flip=(
                    args.trajectory_route_put_endpoint_opposite_flip
                ),
                put_post_release_retry=(
                    args.trajectory_route_put_post_release_retry
                ),
                put_preclose_reach_gate_m=(
                    args.trajectory_route_put_preclose_reach_gate
                ),
                put_release_guard=args.trajectory_route_put_release_guard,
                put_release_settled_pose_fallback=(
                    args.trajectory_route_put_release_settled_pose_fallback
                ),
                put_release_settled_pose_fallback_route_indices=tuple(
                    args.trajectory_route_put_release_settled_pose_fallback_route_indices
                ),
                put_release_height_calibration=(
                    args.trajectory_route_put_release_height_calibration
                ),
                put_release_matched_geometry=(
                    args.trajectory_route_put_release_matched_geometry
                ),
                put_release_visual_alignment=(
                    args.trajectory_route_put_release_visual_alignment
                ),
                put_release_visual_height_only=(
                    args.trajectory_route_put_release_visual_height_only
                ),
                put_release_route_handle_geometry=(
                    args.trajectory_route_put_release_route_handle_geometry
                ),
                put_visual_insertion_depth_m=(
                    args.trajectory_route_put_visual_insertion_depth
                ),
                put_release_position_tolerance_m=(
                    args.trajectory_route_put_release_position_tolerance
                ),
                put_contact_insertion_search=(
                    args.trajectory_route_put_contact_insertion_search
                ),
                put_direct_tip_alignment=(
                    args.trajectory_route_put_direct_tip_alignment
                ),
                put_release_drop_height_m=(
                    args.trajectory_route_put_release_drop_height
                ),
                put_release_drop_xy_offset=tuple(
                    args.trajectory_route_put_release_drop_xy_offset
                ),
                put_online_tip_servo=args.trajectory_route_put_online_tip_servo,
                put_carry_tip_memory=args.trajectory_route_put_carry_tip_memory,
                put_wrist_carry_servo=args.trajectory_route_put_wrist_carry_servo,
                put_grasp_transform_compensation=tuple(
                    args.trajectory_route_put_grasp_transform_compensation
                ),
                slide_handle_alignment=args.trajectory_route_slide_handle_alignment,
                slide_alignment_max_shift_m=(
                    args.trajectory_route_slide_alignment_max_shift
                ),
                slide_global_fallback_max_shift_m=(
                    args.trajectory_route_slide_global_fallback_max_shift
                ),
                slide_wide_alignment_z_correction_m=(
                    args.trajectory_route_slide_wide_alignment_z_correction
                ),
                slide_low_distance_rank2_threshold=getattr(
                    args,
                    "trajectory_route_slide_low_distance_rank2_threshold",
                    0.0,
                ),
                slide_rank1_initial_route_indices=tuple(
                    args.trajectory_route_slide_rank1_initial_route_indices
                ),
                slide_pull_position_only_route_indices=tuple(
                    args.trajectory_route_slide_pull_position_only_route_indices
                ),
                slide_broad_handle_route_indices=tuple(
                    args.trajectory_route_slide_broad_handle_route_indices
                ),
                slide_broad_handle_grasp_reference_index=(
                    args.trajectory_route_slide_broad_handle_grasp_reference_index
                ),
                slide_alignment_quantize_route_indices=tuple(
                    args.trajectory_route_slide_alignment_quantize_route_indices
                ),
                slide_alignment_quantization_m=(
                    args.trajectory_route_slide_alignment_quantization
                ),
                slide_preclose_reach_gate_m=(
                    args.trajectory_route_slide_preclose_reach_gate
                ),
                slide_pull_extension_m=args.trajectory_route_slide_pull_extension,
                slide_wide_recovery_route_indices=tuple(
                    args.trajectory_route_slide_wide_recovery_route_indices
                ),
                slide_outcome_diagnostics=(
                    args.trajectory_route_slide_outcome_diagnostics
                ),
                slide_observed_pull_completion=(
                    args.trajectory_route_slide_observed_pull_completion
                ),
                slide_observed_release_route_indices=tuple(
                    args.trajectory_route_slide_observed_release_route_indices
                ),
                slide_observed_release_displacement_m=(
                    args.trajectory_route_slide_observed_release_displacement
                ),
                slide_observed_release_confirmations=(
                    args.trajectory_route_slide_observed_release_confirmations
                ),
                slide_observed_axis_route_indices=tuple(
                    args.trajectory_route_slide_observed_axis_route_indices
                ),
                slide_observed_axis_min_displacement_m=(
                    args.trajectory_route_slide_observed_axis_min_displacement
                ),
                slide_pose_gated_forward_route_indices=tuple(
                    args.trajectory_route_slide_pose_gated_forward_route_indices
                ),
                slide_pose_gated_side_entry_lead_frames=(
                    args.trajectory_route_slide_pose_gated_side_entry_lead_frames
                ),
                slide_pose_gated_staged_side_entry=(
                    args.trajectory_route_slide_pose_gated_staged_side_entry
                ),
                slide_pose_gated_yaw_offset_rad=(
                    args.trajectory_route_slide_pose_gated_yaw_offset_rad
                ),
                slide_forced_route_index=(
                    args.trajectory_route_slide_forced_route_index
                ),
                slide_forced_route_initial_route_indices=tuple(
                    args.trajectory_route_slide_forced_route_initial_route_indices
                ),
                slide_temporal_static_alignment_route_indices=tuple(
                    args.trajectory_route_slide_temporal_static_alignment_route_indices
                ),
                slide_scene_yaw_route_indices=tuple(
                    args.trajectory_route_slide_scene_yaw_route_indices
                ),
                open_box_alignment=args.trajectory_route_open_box_alignment,
                open_box_max_shift_m=args.trajectory_route_open_box_max_shift,
                open_fridge_alignment=(
                    args.trajectory_route_open_fridge_alignment
                ),
                open_fridge_alignment_min_retrieval_distance=(
                    args.trajectory_route_open_fridge_alignment_min_retrieval_distance
                ),
                open_fridge_front_coarse_alignment=(
                    args.trajectory_route_open_fridge_front_coarse_alignment
                ),
                open_fridge_arc_extension_m=(
                    args.trajectory_route_open_fridge_arc_extension
                ),
                open_fridge_arc_extension_route_indices=tuple(
                    args.trajectory_route_open_fridge_arc_extension_route_indices
                ),
                toilet_seat_arc_extension_m=(
                    args.trajectory_route_toilet_seat_arc_extension
                ),
                toilet_seat_arc_extension_route_indices=tuple(
                    args.trajectory_route_toilet_seat_arc_extension_route_indices
                ),
                open_fridge_max_shift_m=(
                    args.trajectory_route_open_fridge_max_shift
                ),
                open_fridge_orientation_yaw_cap_rad=(
                    args.trajectory_route_open_fridge_orientation_yaw_cap
                ),
                open_fridge_stage_recovery=(
                    args.trajectory_route_open_fridge_stage_recovery
                ),
                open_fridge_relative_stall_rebase=getattr(
                    args,
                    "trajectory_route_open_fridge_relative_stall_rebase",
                    False,
                ),
                open_fridge_relative_stall_rebase_max_shift_m=getattr(
                    args,
                    "trajectory_route_open_fridge_relative_stall_rebase_max_shift",
                    0.12,
                ),
                open_fridge_relative_stall_rebase_max_attempts=getattr(
                    args,
                    "trajectory_route_open_fridge_relative_stall_rebase_max_attempts",
                    1,
                ),
                open_fridge_progress_route_splice=getattr(
                    args,
                    "trajectory_route_open_fridge_progress_route_splice",
                    False,
                ),
                open_fridge_progress_route_splice_max_shift_m=getattr(
                    args,
                    "trajectory_route_open_fridge_progress_route_splice_max_shift",
                    0.15,
                ),
                open_fridge_rank2_fallback=getattr(
                    args, "trajectory_route_open_fridge_rank2_fallback", False
                ),
                open_fridge_rank5_fallback=getattr(
                    args, "trajectory_route_open_fridge_rank5_fallback", False
                ),
                open_fridge_rank5_near_tie_margin=getattr(
                    args, "trajectory_route_open_fridge_rank5_near_tie_margin", 0.0
                ),
                open_fridge_base_only_route_indices=tuple(
                    args.trajectory_route_open_fridge_base_only_route_indices
                ),
                open_fridge_rank4_initial_route_indices=tuple(
                    args.trajectory_route_open_fridge_rank4_initial_route_indices
                ),
                toilet_rank1_initial_route_indices=tuple(
                    args.trajectory_route_toilet_rank1_initial_route_indices
                ),
                toilet_rank1_max_retrieval_distance=(
                    args.trajectory_route_toilet_rank1_max_retrieval_distance
                ),
                close_microwave_rank2_initial_route_indices=tuple(
                    args.trajectory_route_close_microwave_rank2_initial_route_indices
                ),
                open_microwave_rank2_initial_route_indices=tuple(
                    args.trajectory_route_open_microwave_rank2_initial_route_indices
                ),
                unplug_rank1_initial_route_indices=tuple(
                    args.trajectory_route_unplug_rank1_initial_route_indices
                ),
                open_microwave_alignment=(
                    args.trajectory_route_open_microwave_alignment
                ),
                open_microwave_max_shift_m=(
                    args.trajectory_route_open_microwave_max_shift
                ),
                open_microwave_original_route_retry=(
                    args.trajectory_route_open_microwave_original_route_retry
                ),
                open_microwave_outcome_diagnostics=getattr(
                    args, "trajectory_route_open_microwave_outcome_diagnostics", False
                ),
                open_microwave_rank2_fallback=getattr(
                    args, "trajectory_route_open_microwave_rank2_fallback", False
                ),
                route_metric_projection=route_metric_projection,
                route_metric_task_log_scales=route_metric_task_log_scales,
                route_metric_blend_alpha=route_metric_blend_alpha,
                route_metric_task_projections=route_metric_task_projections,
                route_metric_blend_alpha_by_task=route_metric_blend_alpha_by_task,
                route_outcome_model=route_outcome_model,
            )
            if "put_umbrella_in_umbrella_stand" in self.trajectory_route_tasks:
                print(
                    "[eiwam-rlbench] put route feature configuration "
                    f"online_tip_servo_arg={args.trajectory_route_put_online_tip_servo} "
                    f"online_tip_servo_runtime={self.trajectory_route.put_online_tip_servo} "
                    f"carry_tip_memory={self.trajectory_route.put_carry_tip_memory} "
                    f"visual_height_only={args.trajectory_route_put_release_visual_height_only}",
                    flush=True,
                )
        elif self.trajectory_route_tasks:
            raise ValueError("trajectory-route tasks require --trajectory-route-root")
        if min(
            args.trajectory_route_lookahead,
            args.trajectory_route_search_ahead,
        ) < 1 or args.trajectory_route_search_back < 0:
            raise ValueError("invalid trajectory-route cursor settings")
        if min(
            args.trajectory_route_max_step,
            args.trajectory_route_max_rotation,
        ) <= 0.0:
            raise ValueError("trajectory-route action limits must be positive")
        if not 0.0 <= args.trajectory_route_slide_pull_max_step <= 0.04:
            raise ValueError("slide pull maximum step must be in [0, 0.04] metres")
        if not 0.0 <= args.trajectory_route_plug_contact_max_step <= 0.04:
            raise ValueError("plug contact maximum step must be in [0, 0.04] metres")
        if not 0.0 <= args.trajectory_route_put_visual_insertion_depth <= 0.05:
            raise ValueError("put visual insertion depth must be in [0, 0.05] metres")
        if not 0.0005 <= args.trajectory_route_put_release_position_tolerance <= 0.01:
            raise ValueError("put release position tolerance must be in [0.0005, 0.01] metres")
        if not 0.0 <= args.trajectory_route_put_release_drop_height <= 0.08:
            raise ValueError("put release drop height must be in [0, 0.08] metres")
        if np.linalg.norm(args.trajectory_route_put_release_drop_xy_offset) > 0.065:
            raise ValueError("put release drop XY offset exceeds 65 mm bound")
        self.position_only_tasks = frozenset(args.position_only_tasks)
        unknown_position_only = self.position_only_tasks - set(self.tasks)
        if unknown_position_only:
            raise ValueError(
                f"position-only tasks are absent from checkpoint vocabulary: {sorted(unknown_position_only)}"
            )
        self.gripper_latch_tasks = frozenset(args.gripper_latch_tasks)
        unknown_gripper_latch = self.gripper_latch_tasks - set(self.tasks)
        if unknown_gripper_latch:
            raise ValueError(
                "gripper-latch tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_gripper_latch)}"
            )
        self.correction_gate_tasks = frozenset(args.correction_gate_tasks)
        unknown_correction_gate = self.correction_gate_tasks - set(self.tasks)
        if unknown_correction_gate:
            raise ValueError(
                "correction-gate tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_correction_gate)}"
            )
        if self.correction_gate_tasks and self.model.task_action_rank <= 0:
            raise ValueError("correction gating requires a task-action residual checkpoint")
        if not 0.0 <= float(args.correction_gate_scale) <= 1.0:
            raise ValueError("correction-gate scale must be in [0, 1]")
        self.contact_recovery_tasks = frozenset(args.contact_recovery_tasks)
        unknown_contact_recovery = self.contact_recovery_tasks - set(self.tasks)
        if unknown_contact_recovery:
            raise ValueError(
                "contact-recovery tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_contact_recovery)}"
            )
        self.contact_recovery: dict[str, dict[str, np.ndarray]] = {}
        if args.contact_recovery_calibration is not None:
            artifact = json.loads(Path(args.contact_recovery_calibration).read_text())
            if artifact.get("schema") not in {
                "sparseroute-wam.rlbench-contact-recovery.v1",
                "sparseroute-wam.rlbench-contact-recovery.v2",
                "sparseroute-wam.rlbench-contact-recovery.v3",
            }:
                raise ValueError("unsupported RLBench contact-recovery calibration")
            if artifact.get("source_split") != "train" or artifact.get("test_data_used") is not False:
                raise ValueError("contact recovery must be fitted from train split without test data")
            for task_name, route in artifact.get("tasks", {}).items():
                self.contact_recovery[task_name] = {
                    "ee_xyz": np.asarray(route["ee_xyz"], dtype=np.float32),
                    "delta_xyz": np.asarray(route["delta_xyz"], dtype=np.float32),
                    "gripper": np.asarray(route["gripper"], dtype=np.float32),
                }
                for key in (
                    "ee_quat", "target_xyz", "target_quat", "target_gripper",
                    "progress", "target_progress",
                ):
                    if key in route:
                        self.contact_recovery[task_name][key] = np.asarray(
                            route[key], dtype=np.float32
                        )
        missing_contact_recovery = self.contact_recovery_tasks - set(self.contact_recovery)
        if missing_contact_recovery:
            raise ValueError(
                "contact-recovery calibration is missing enabled tasks: "
                f"{sorted(missing_contact_recovery)}"
            )
        self.visual_recovery_tasks = frozenset(args.visual_recovery_tasks)
        unknown_visual_recovery = self.visual_recovery_tasks - set(self.tasks)
        if unknown_visual_recovery:
            raise ValueError(
                "visual-recovery tasks are absent from checkpoint vocabulary: "
                f"{sorted(unknown_visual_recovery)}"
            )
        overlap = self.visual_recovery_tasks & self.contact_recovery_tasks
        if overlap:
            raise ValueError(
                "contact and visual recovery routes must be mutually exclusive: "
                f"{sorted(overlap)}"
            )
        self.visual_recovery: dict[str, dict[str, np.ndarray]] = {}
        self.visual_recovery_visual_weights: dict[str, float] = {}
        if args.visual_recovery_calibration is not None:
            artifact_path = Path(args.visual_recovery_calibration)
            artifact = json.loads(artifact_path.read_text())
            if artifact.get("schema") != "sparseroute-wam.rlbench-visual-tube-recovery.v1":
                raise ValueError("unsupported RLBench visual-recovery calibration")
            if (
                artifact.get("source_split") != "train"
                or artifact.get("validation_data_used") is not False
                or artifact.get("test_data_used") is not False
            ):
                raise ValueError(
                    "visual recovery must be fitted from train split without validation/test data"
                )
            for task_name, task_record in artifact.get("tasks", {}).items():
                payload_path = artifact_path.parent / task_record["payload"]
                with np.load(payload_path, allow_pickle=False) as payload:
                    self.visual_recovery[task_name] = {
                        key: np.asarray(payload[key], dtype=np.float32)
                        for key in payload.files
                    }
                proxy = task_record.get("leave_one_train_episode_out_proxy", {})
                self.visual_recovery_visual_weights[task_name] = float(
                    proxy.get("selected_visual_weight_m", 0.04)
                )
        missing_visual_recovery = self.visual_recovery_tasks - set(self.visual_recovery)
        if missing_visual_recovery:
            raise ValueError(
                "visual-recovery calibration is missing enabled tasks: "
                f"{sorted(missing_visual_recovery)}"
            )
        self.reach_target_calibration = None
        if args.reach_target_calibration is not None:
            calibration = json.loads(Path(args.reach_target_calibration).read_text())
            if calibration.get("schema") not in {
                "sparseroute-wam.rlbench-reach-visual-calibration.v2",
                "sparseroute-wam.rlbench-reach-visual-calibration.v3",
            }:
                raise ValueError("unsupported reach-target calibration artifact")
            if calibration.get("test_data_used") is not False:
                raise ValueError("reach-target calibration must assert test_data_used=false")
            self.reach_target_calibration = calibration
        manifest_path = Path(args.manifest or checkpoint["manifest"])
        manifest = json.loads(manifest_path.read_text())
        self.normalizer = RLBenchNormalizer.from_dict(manifest["normalization"]["train"])
        if int(checkpoint["ei_config"].get("action_tempo_hidden", 0)):
            config = checkpoint["ei_config"]
            if (
                list(config["action_tempo_mean_xyz"]) != list(self.normalizer.action_mean[:3])
                or list(config["action_tempo_std_xyz"]) != list(self.normalizer.action_std[:3])
            ):
                raise ValueError("learned action tempo uses mismatched train normalization")
        if int(checkpoint["ei_config"].get("action_residual_hidden", 0)):
            config = checkpoint["ei_config"]
            if (
                list(config["action_residual_mean_xyz"]) != list(self.normalizer.action_mean[:3])
                or list(config["action_residual_std_xyz"]) != list(self.normalizer.action_std[:3])
            ):
                raise ValueError("learned action residual uses mismatched train normalization")
        self.state_representation = str(
            checkpoint["ei_config"].get("state_representation", "joint_gripper")
        )
        manifest_state = str(manifest.get("state_representation", "joint_gripper"))
        if self.state_representation != manifest_state:
            raise ValueError("checkpoint/manifest RLBench state representation mismatch")
        self.persistent_initial_frame = bool(
            checkpoint["ei_config"].get("persistent_initial_frame", False)
        )
        if self.persistent_initial_frame != bool(
            manifest.get("persistent_initial_frame", False)
        ):
            raise ValueError("checkpoint/manifest persistent-frame contract mismatch")
        self.safety = manifest.get("action_safety_contract", {})
        self.context_frames = int(base_checkpoint["model_config"]["context_frames"])
        self.image_size = int(manifest["temporal_contract"]["image_size"])
        self.observation_image_size = int(args.observation_image_size or self.image_size)
        if not self.image_size <= self.observation_image_size <= 512:
            raise ValueError("observation image size must be between trained size and 512")
        if self.contact_goal_adapter is not None and self.observation_image_size != 128:
            raise ValueError("contact-goal adapter requires 128-pixel observations")
        self.frame_interval = int(manifest["temporal_contract"]["frame_interval"])
        if self.frame_interval < 1:
            raise ValueError("RLBench frame interval must be positive")
        self.raw_context_frames = (self.context_frames - 1) * self.frame_interval + 1
        self.spatial_grid_size = int(checkpoint["ei_config"].get("spatial_grid_size", 0))
        self.highres_query_grid_size = int(
            checkpoint["ei_config"].get("highres_query_grid_size", 0)
        )
        self.front: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.wrist: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.states: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.initial_front: np.ndarray | None = None
        self.initial_wrist: np.ndarray | None = None
        self.initial_state: np.ndarray | None = None
        self.put_dualview_release_block_count = 0
        self.put_dualview_action_steps = 0
        self.put_route_relative_residual_steps = 0
        self.put_route_relative_grasp_delta: np.ndarray | None = None
        self.put_carry_endpoint_applied = False
        self.put_carry_pose_applied = False
        self.open_fridge_dualview_action_steps = 0
        self.open_fridge_counterfactual_cache: dict[
            tuple[str, int], np.ndarray
        ] = {}
        self.plug_dualview_release_block_count = 0
        self.plug_dualview_candidate_last_index = None
        self.plug_dualview_candidate_stall_count = 0
        self.plug_dualview_ranked_offsets: list[np.ndarray] = []
        self.plug_dualview_action_last_index = None
        self.plug_dualview_action_stall_count = 0
        self.plug_dualview_action_steps = 0
        self.plug_dualview_precontact_adjusted = False
        self.task_index: int | None = None
        self.task_name: str | None = None
        self.current_seed: int | None = None
        self.chunk: np.ndarray | None = None
        self.chunk_index = 0
        self.grounded_target_xyz: np.ndarray | None = None
        self.contact_goal_xyz: np.ndarray | None = None
        self.wrist_contact_goal_xyz: np.ndarray | None = None
        self.gripper_latched_closed = False
        self.gripper_close_hold_remaining = 0
        self.point_route_latched_closed = False
        self.point_route_latest_contact_distance_m = None
        self.ee_history: deque[np.ndarray] = deque(
            maxlen=max(
                2,
                args.contact_recovery_window,
                args.visual_recovery_window,
                args.correction_gate_window,
                args.keypose_route_window,
                *(
                    int(config["window"])
                    for config in self.keypose_route_config_by_task.values()
                ),
            )
        )
        self.policy_step = 0
        self.contact_recovery_remaining = 0
        self.contact_recovery_cooldown_remaining = 0
        self.contact_recovery_progress = 0.0
        self.contact_recovery_trigger_count = 0
        self.visual_recovery_remaining = 0
        self.visual_recovery_cooldown_remaining = 0
        self.visual_recovery_progress = 0.0
        self.correction_gate_remaining = 0
        self.correction_gate_cooldown_remaining = 0
        self.keypose_route_remaining = 0
        self.keypose_route_cooldown_remaining = 0
        self.keypose_route_trigger_count = 0
        self.keypose_observation_progress_value = None
        self.trajectory_route_observation_progress_value = None
        self.trajectory_route_observation_progress_raw_value = None
        self.trajectory_route_observation_progress_best_value = None
        self.trajectory_route_observation_progress_stall_count = 0
        self.trajectory_route_observation_progress_last_cursor = None
        self.trajectory_route_observation_progress_cursor_stall_count = 0
        self.trajectory_route_progress_splice_loss_count = 0
        self.open_fridge_visual_tangent_steps_remaining = 0
        self.open_fridge_visual_tangent_recovery_used = False
        self.trajectory_route_visual_outcome_value = None
        self.trajectory_route_visual_outcome_incomplete_count = 0
        self.trajectory_route_visual_outcome_trigger_count = 0
        self.keypose_chunk_active = False
        self.last_valid_ee_pose: np.ndarray | None = None
        self.invalid_ee_pose_streak = 0
        self.invalid_action_streak = 0
        self.learned_contact_recovery_was_active = False
        self.learned_contact_recovery_hysteresis_remaining = 0
        self.learned_contact_recovery_trigger_count = 0
        self.learned_contact_recovery_cached_residual = np.zeros(6, dtype=np.float32)
        self.learned_contact_recovery_action_queue: deque[np.ndarray] = deque()
        if self.trajectory_route is not None:
            self.trajectory_route.reset()

    def _activate_keypose_route_bundle(self, task_name: str) -> None:
        """Bind only the learned action head routed to the current task."""
        bundle = self.keypose_route_bundle_by_task.get(
            task_name, self.default_keypose_route_bundle
        )
        if bundle is None:
            self.keypose_route = None
            self.keypose_route_kind = None
            self.keypose_observation_progress = None
            self.keypose_target_mean = None
            self.keypose_target_std = None
            self.keypose_target_abs_q995 = None
            self.keypose_gripper_steps = 1
            self.point_route_state_dim = 8
            self.point_route_task_reference_steps = None
            self.point_route_grid_size = None
            self.point_route_world_context_kind = "context"
            return
        self.keypose_route = bundle["route"]
        self.keypose_route_kind = bundle["kind"]
        self.keypose_observation_progress = bundle["observation_progress"]
        self.keypose_target_mean = bundle["target_mean"]
        self.keypose_target_std = bundle["target_std"]
        self.keypose_target_abs_q995 = bundle["target_abs_q995"]
        self.keypose_gripper_steps = int(bundle["gripper_steps"])
        self.point_route_state_dim = int(bundle["state_dim"])
        self.point_route_task_reference_steps = bundle["reference_steps"]
        self.point_route_grid_size = bundle["grid_size"]
        self.point_route_world_context_kind = bundle.get("world_context_kind", "context")

    def _keypose_route_config(self) -> dict[str, float | int]:
        return self.keypose_route_config_by_task.get(
            self.task_name or "", self.default_keypose_route_config
        )

    def reset(self, task_name: str, seed: int | None = None) -> None:
        if task_name not in self.tasks:
            raise ValueError(f"task is absent from frozen MT15 vocabulary: {task_name!r}")
        self.task_index = self.tasks.index(task_name)
        self.task_name = task_name
        self._activate_keypose_route_bundle(task_name)
        if self.action_branch_gate_logits is None:
            self.point_route_episode_active = task_name in self.keypose_route_tasks
        else:
            gate_logit = float(self.action_branch_gate_logits[self.task_index])
            self.point_route_episode_active = gate_logit > 0.0
            print(
                "[eiwam-rlbench] train-reward learned action branch "
                f"task={task_name} logit={gate_logit:.3f} "
                f"branch={'point' if self.point_route_episode_active else 'wam'}",
                flush=True,
            )
        self.current_seed = None if seed is None else int(seed)
        if seed is not None:
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        self.front.clear(); self.wrist.clear(); self.states.clear()
        self.initial_front = None; self.initial_wrist = None; self.initial_state = None
        self.put_dualview_release_block_count = 0
        self.put_dualview_action_steps = 0
        self.put_route_relative_residual_steps = 0
        self.put_route_relative_grasp_delta = None
        self.put_carry_endpoint_applied = False
        self.put_carry_pose_applied = False
        self.open_fridge_dualview_action_steps = 0
        self.open_fridge_counterfactual_cache.clear()
        self.plug_dualview_release_block_count = 0
        self.plug_dualview_candidate_last_index = None
        self.plug_dualview_candidate_stall_count = 0
        self.plug_dualview_ranked_offsets = []
        self.plug_dualview_action_last_index = None
        self.plug_dualview_action_stall_count = 0
        self.plug_dualview_action_steps = 0
        self.plug_dualview_precontact_adjusted = False
        self.chunk = None; self.chunk_index = 0
        self.grounded_target_xyz = None
        self.contact_goal_xyz = None
        self.wrist_contact_goal_xyz = None
        self.gripper_latched_closed = False
        self.gripper_close_hold_remaining = 0
        self.point_route_latched_closed = False
        self.point_route_latest_contact_distance_m = None
        self.ee_history.clear()
        self.policy_step = 0
        self.contact_recovery_remaining = 0
        self.contact_recovery_cooldown_remaining = 0
        self.contact_recovery_progress = 0.0
        self.contact_recovery_trigger_count = 0
        self.visual_recovery_remaining = 0
        self.visual_recovery_cooldown_remaining = 0
        self.visual_recovery_progress = 0.0
        self.correction_gate_remaining = 0
        self.correction_gate_cooldown_remaining = 0
        self.keypose_route_remaining = 0
        self.keypose_route_cooldown_remaining = 0
        self.keypose_route_trigger_count = 0
        self.keypose_observation_progress_value = None
        self.trajectory_route_observation_progress_value = None
        self.trajectory_route_observation_progress_raw_value = None
        self.trajectory_route_observation_progress_best_value = None
        self.trajectory_route_observation_progress_stall_count = 0
        self.trajectory_route_observation_progress_last_cursor = None
        self.trajectory_route_observation_progress_cursor_stall_count = 0
        self.trajectory_route_progress_splice_loss_count = 0
        self.open_fridge_visual_tangent_steps_remaining = 0
        self.open_fridge_visual_tangent_recovery_used = False
        self.trajectory_route_visual_outcome_value = None
        self.trajectory_route_visual_outcome_incomplete_count = 0
        self.trajectory_route_visual_outcome_trigger_count = 0
        self.keypose_chunk_active = False
        self.last_valid_ee_pose = None
        self.invalid_ee_pose_streak = 0
        self.invalid_action_streak = 0
        self.learned_contact_recovery_was_active = False
        self.learned_contact_recovery_hysteresis_remaining = 0
        self.learned_contact_recovery_trigger_count = 0
        self.learned_contact_recovery_cached_residual.fill(0.0)
        self.learned_contact_recovery_action_queue.clear()
        if self.trajectory_route is not None:
            self.trajectory_route.reset()

    def _image(self, image: np.ndarray) -> np.ndarray:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        return np.asarray(
            Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
                (self.observation_image_size, self.observation_image_size), resampling
            ),
            dtype=np.uint8,
        )

    def _append_context(self, message: dict, images: dict[str, np.ndarray]) -> None:
        if self.task_index is None:
            raise RuntimeError("policy must receive reset with an MT15 task_name before act")
        if "focus" not in images or "wrist" not in images:
            raise ValueError("EI-WAM RLBench requires front and wrist images")
        if self.state_representation == "joint_gripper":
            proprio = np.asarray(message.get("joint", []), dtype=np.float32).reshape(-1)
            if proprio.size < 7:
                raise ValueError("RLBench act message requires seven Panda joints")
        elif self.state_representation == "ee_pose_gripper":
            proprio = np.asarray(message.get("ee_pose", []), dtype=np.float32).reshape(-1)
            if proprio.size < 7:
                raise ValueError("RLBench act message requires a seven-dimensional EE pose")
        else:
            raise ValueError(f"unsupported RLBench state representation: {self.state_representation}")
        state = np.concatenate(
            [proprio[:7], [float(message.get("gripper", 1.0))]]
        ).astype(np.float32)
        front = self._image(images["focus"])
        wrist = self._image(images["wrist"])
        if self.initial_front is None:
            self.initial_front = front.copy()
            self.initial_wrist = wrist.copy()
            self.initial_state = state.copy()
        self.front.append(front)
        self.wrist.append(wrist)
        self.states.append(state)
        while len(self.front) < self.raw_context_frames:
            self.front.appendleft(self.front[0].copy())
            self.wrist.appendleft(self.wrist[0].copy())
            self.states.appendleft(self.states[0].copy())

    def _strided_context(
        self, values: deque[np.ndarray], initial: np.ndarray | None = None
    ) -> list[np.ndarray]:
        if len(values) != self.raw_context_frames:
            raise RuntimeError(
                f"raw RLBench context has {len(values)} frames, expected {self.raw_context_frames}"
            )
        selected = list(values)[:: self.frame_interval]
        if self.persistent_initial_frame:
            if initial is None:
                raise RuntimeError("persistent RLBench context is missing its initial value")
            selected[0] = initial
        if len(selected) != self.context_frames:
            raise RuntimeError("strided RLBench context does not match model context length")
        return selected

    def _tensor_images(
        self, values: deque[np.ndarray], initial: np.ndarray | None
    ) -> torch.Tensor:
        array = np.stack(self._strided_context(values, initial))
        # Keep the frozen visual encoder on its 64-pixel training contract;
        # only the separate spatial grids may use a sharper observation.
        if self.observation_image_size != self.image_size:
            resampling = getattr(Image, "Resampling", Image).BILINEAR
            array = np.stack([
                np.asarray(Image.fromarray(frame).resize(
                    (self.image_size, self.image_size), resampling
                ), dtype=np.uint8)
                for frame in array
            ])
        return torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).unsqueeze(0).to(self.device)

    def _tensor_spatial(self, grid_size: int | None = None) -> torch.Tensor:
        grid_size = self.spatial_grid_size if grid_size is None else int(grid_size)
        if grid_size <= 0:
            raise RuntimeError("spatial tensor requested for a non-spatial checkpoint")
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        pairs = []
        for front, wrist in zip(
            self._strided_context(self.front, self.initial_front),
            self._strided_context(self.wrist, self.initial_wrist),
        ):
            views = []
            for image in (front, wrist):
                grid = np.asarray(
                    Image.fromarray(image).resize(
                        (grid_size, grid_size), resampling
                    ),
                    dtype=np.uint8,
                )
                views.append(grid.transpose(2, 0, 1))
            pairs.append(np.stack(views))
        array = np.stack(pairs)
        return torch.from_numpy(array.copy()).float().div(127.5).sub(1.0).unsqueeze(0).to(self.device)

    def _current_visual_feature(self) -> np.ndarray:
        """Encode only the latest observable front/wrist pair for retrieval."""
        front = self._tensor_images(self.front, self.initial_front)[:, -1]
        wrist = self._tensor_images(self.wrist, self.initial_wrist)[:, -1]
        features = (
            self.model.backbone.visual(torch.cat((front, wrist), dim=0))
            .float()
            .mean(dim=0)
        )
        features /= torch.clamp(torch.linalg.vector_norm(features), min=1e-8)
        return features.cpu().numpy().astype(np.float32)

    def _initial_contact_goal_xyz(self) -> np.ndarray:
        if self.contact_goal_xyz is not None:
            return self.contact_goal_xyz
        if self.contact_goal_heatmap is None or self.initial_front is None:
            raise RuntimeError("contact-goal heatmap or initial RGB is unavailable")
        rgb = self.initial_front
        image = (torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()
                 .div(255.0).unsqueeze(0).to(self.device))
        logits = self.contact_goal_heatmap(image)
        pixel = (local_peak_pixel(logits) if self.contact_goal_decoder == "local_peak"
                 else expected_pixel(logits))[0].cpu().numpy()
        payload = self.contact_goal_heatmap_payload
        self.contact_goal_xyz = unproject_at_height(
            pixel, float(payload["mean_z"]), payload["intrinsic"],
            payload["camera_to_world"])
        print("[eiwam-rlbench] learned initial contact goal "
              f"task={self.task_name} xyz={self.contact_goal_xyz.tolist()}", flush=True)
        return self.contact_goal_xyz

    def _wrist_contact_ready_probability(self, ee_pose: np.ndarray) -> float:
        if self.wrist_contact_gate is None or not self.wrist:
            raise RuntimeError("wrist contact gate or current wrist RGB is unavailable")
        wrist = (torch.from_numpy(self.wrist[-1].copy()).permute(2, 0, 1)
                 .float().div(255.0).unsqueeze(0).to(self.device))
        if self.wrist_contact_goal_xyz is None:
            front = (torch.from_numpy(self.initial_front.copy()).permute(2, 0, 1)
                     .float().div(255.0).unsqueeze(0).to(self.device))
            pixel = local_peak_pixel(self.contact_goal_heatmap(front))[0].cpu().numpy()
            payload = self.contact_goal_heatmap_payload
            self.wrist_contact_goal_xyz = unproject_at_height(
                pixel, float(payload["mean_z"]), payload["intrinsic"],
                payload["camera_to_world"])
        goal = self.wrist_contact_goal_xyz
        geometry = torch.as_tensor(
            np.r_[(goal - ee_pose[:3]) / 0.25, ee_pose[3:7]],
            device=self.device, dtype=torch.float32).unsqueeze(0)
        return float(self.wrist_contact_gate(wrist, geometry).sigmoid()[0].cpu())

    def _dualview_frozen_features(
        self, front_image: np.ndarray, wrist_image: np.ndarray
    ) -> np.ndarray:
        """Return separate raw front/wrist features in cache-compatible order."""
        array = np.stack((front_image, wrist_image))
        tensor = (
            torch.from_numpy(array.copy())
            .permute(0, 3, 1, 2)
            .float()
            .div(127.5)
            .sub(1.0)
            .to(self.device)
        )
        return (
            self.model.backbone.visual(tensor)
            .float()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def _apply_put_dualview_delta_release_gate(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Delay release only when the action-conditioned world expert disagrees."""
        expert = self.put_dualview_delta_expert
        if (
            expert is None
            or self.task_name != PUT_TASK
            or self.trajectory_route is None
            or self.trajectory_route.selected is None
            or self.trajectory_route.umbrella_recovery_phase is not None
            or float(current_gripper) >= 0.5
            or float(target[7]) < 0.5
        ):
            return target
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Put dual-view gate is missing the initial RGB pair")
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        action_chunk = build_transformed_route_action_chunk(
            self.trajectory_route,
            self.action_adapter,
            self.normalizer,
            # The route target is the next pose/action while the visual input
            # is the current observation.  Converted demonstrations define
            # action[t] as the transition from frame t to t+1.
            max(int(target_index) - 1, 0),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        prediction = expert.predict(visual_input, action_chunk)
        ready = (
            int(prediction["phase"]) == 1
            and float(prediction["release_probability"])
            >= float(self.args.trajectory_route_put_dualview_release_threshold)
        )
        print(
            "[eiwam-rlbench] Put dual-view world-action release evidence "
            f"step={self.policy_step} route_index={target_index} "
            f"phase={prediction['phase']} "
            f"phase_p={prediction['phase_probability'].tolist()} "
            f"release_p={prediction['release_probability']:.4f} "
            f"delta_norm={prediction['future_delta_norm']:.4f} "
            f"visual_mean_abs_z={prediction['visual_mean_abs_z']:.3f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"visual_gt3={prediction['visual_fraction_abs_z_gt_3']:.3f} "
            f"action_mean_abs_z={prediction['action_mean_abs_z']:.3f} "
            f"action_max_abs_z={prediction['action_max_abs_z']:.3f} "
            f"action_gt3={prediction['action_fraction_abs_z_gt_3']:.3f} "
            f"experts={prediction['routes']} ready={ready}",
            flush=True,
        )
        if ready:
            self.put_dualview_release_block_count = 0
            return target
        confident_missing_carry = (
            self.args.trajectory_route_put_dualview_regrasp
            and int(prediction["phase"]) == 0
            and float(prediction["phase_probability"][0]) >= 0.98
            and float(prediction["release_probability"]) <= 0.01
            and self.put_dualview_release_block_count >= 1
        )
        if (
            confident_missing_carry
            and self.trajectory_route.request_world_predicted_umbrella_regrasp(
                images["focus"],
                images["wrist"],
                images.get("front_points"),
                images.get("wrist_points"),
                alternate_rank=(
                    self.args.trajectory_route_put_dualview_regrasp_alternate_rank
                ),
            )
        ):
            self.put_dualview_release_block_count = 0
            self.put_dualview_action_steps = 0
            guarded = target.copy()
            guarded[7] = 0.0
            print(
                "[eiwam-rlbench] Put dual-view world-action expert requested "
                "one bounded route regrasp",
                flush=True,
            )
            return guarded
        self.put_dualview_release_block_count += 1
        if self.put_dualview_release_block_count > int(
            self.args.trajectory_route_put_dualview_max_block_steps
        ):
            print(
                "[eiwam-rlbench] Put dual-view release fail-safe reached; "
                "preserving the accepted route action",
                flush=True,
            )
            return target
        guarded = target.copy()
        guarded[7] = 0.0
        return guarded

    def _put_dualview_action_proposal(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Predict a short closed-gripper insertion action before Put release."""
        expert = self.put_dualview_delta_expert
        route = self.trajectory_route
        if (
            expert is None
            or not self.args.trajectory_route_put_dualview_action_head
            or self.task_name != PUT_TASK
            or route is None
            or route.selected is None
            or route.umbrella_recovery_phase is not None
            or float(current_gripper) >= 0.5
            or float(target[7]) < 0.5
            or self.put_dualview_action_steps
            >= int(self.args.trajectory_route_put_dualview_action_max_steps)
        ):
            return None
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Put action head is missing initial RGB")
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        action_chunk = build_transformed_route_action_chunk(
            route,
            self.action_adapter,
            self.normalizer,
            max(int(target_index) - 1, 0),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        prediction = expert.predict(visual_input, action_chunk)
        proposed_normalized = prediction.get("proposed_normalized_action")
        if proposed_normalized is None:
            raise RuntimeError("Put checkpoint has no action proposal head")
        proposed = self.normalizer.denormalize_actions(
            np.asarray(proposed_normalized, np.float32).reshape(1, 7)
        )[0]
        if not np.all(np.isfinite(proposed)):
            raise RuntimeError("Put world-action head emitted non-finite action")
        proposed[6] = 0.0
        max_step = float(self.args.trajectory_route_put_dualview_action_max_step)
        magnitude = float(np.linalg.norm(proposed[:3]))
        if magnitude > max_step:
            proposed[:3] *= max_step / magnitude
        self.put_dualview_action_steps += 1
        print(
            "[eiwam-rlbench] Put dual-view world-action proposal "
            f"step={self.policy_step} route_index={target_index} "
            f"pulse={self.put_dualview_action_steps} "
            f"translation={proposed[:3].tolist()} "
            f"rotation={proposed[3:6].tolist()} "
            f"phase={prediction['phase']} "
            f"release_p={prediction['release_probability']:.4f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"action_max_abs_z={prediction['action_max_abs_z']:.3f} "
            f"experts={prediction['routes']}",
            flush=True,
        )
        return proposed.astype(np.float32)

    def _put_route_relative_residual_proposal(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Correct a demonstrated release action from live/reference visual error."""
        expert = self.put_route_relative_residual_expert
        route = self.trajectory_route
        grasp_transition = float(current_gripper) >= 0.5 and float(target[7]) < 0.5
        release_transition = float(current_gripper) < 0.5 and float(target[7]) >= 0.5
        release_indices = np.flatnonzero(
            (route.selected.gripper[:-1] < 0.5)
            & (route.selected.gripper[1:] >= 0.5)
        ) if route is not None and route.selected is not None else np.asarray([], np.int64)
        release_index = int(release_indices[0] + 1) if release_indices.size else -1
        terminal_window_active = bool(
            int(self.args.trajectory_route_put_relative_terminal_window) > 0
            and float(current_gripper) < 0.5
            and release_index >= 0
            and int(target_index)
            >= release_index - int(self.args.trajectory_route_put_relative_terminal_window)
            and int(target_index) <= release_index
        )
        propagate_release = (
            release_transition
            and self.args.trajectory_route_put_relative_propagate_grasp_delta
            and self.put_route_relative_grasp_delta is not None
        )
        if (
            expert is None
            or self.task_name != PUT_TASK
            or route is None
            or route.selected is None
            or route.umbrella_recovery_phase is not None
            or not (grasp_transition or release_transition or terminal_window_active)
            or (
                self.args.trajectory_route_put_relative_residual_grasp_only
                and not grasp_transition
                and not propagate_release
            )
            or self.put_route_relative_residual_steps
            >= int(self.args.trajectory_route_put_relative_residual_max_steps)
        ):
            return None
        action_chunk = build_transformed_route_action_chunk(
            route,
            self.action_adapter,
            self.normalizer,
            max(int(target_index) - 1, 0),
            horizon=8,
            frame_interval=self.frame_interval,
        )
        route_action = self.normalizer.denormalize_actions(
            np.asarray(action_chunk[:7], np.float32).reshape(1, 7)
        )[0]
        if propagate_release:
            corrected = route_action.copy()
            corrected[:3] += self.put_route_relative_grasp_delta
            prediction = {
                "residual_normalized_action": np.zeros(7, np.float32),
                "visual_max_abs_z": 0.0,
                "routes": [],
            }
        else:
            current = self._dualview_frozen_features(images["focus"], images["wrist"])
            reference = expert.reference_feature(route.selected.path, target_index)
            prediction = expert.predict(current, reference, action_chunk[:7])
            corrected = self.normalizer.denormalize_actions(
                np.asarray(prediction["corrected_normalized_action"], np.float32).reshape(1, 7)
            )[0]
        if not np.all(np.isfinite(corrected)):
            raise RuntimeError("Put route-relative expert emitted non-finite action")
        corrected[6] = 0.0
        max_step = float(self.args.trajectory_route_put_relative_residual_max_step)
        magnitude = float(np.linalg.norm(corrected[:3]))
        if magnitude > max_step:
            corrected[:3] *= max_step / magnitude
        rotation = float(np.linalg.norm(corrected[3:6]))
        if rotation > 0.15:
            corrected[3:6] *= 0.15 / rotation
        if grasp_transition:
            self.put_route_relative_grasp_delta = (
                corrected[:3] - route_action[:3]
            ).astype(np.float32)
            if self.args.trajectory_route_put_relative_persist_grasp_delta:
                selected = route.selected
                route.selected = replace(
                    selected,
                    final_translation_offset=(
                        selected.final_translation_offset
                        + self.put_route_relative_grasp_delta
                    ).astype(np.float32),
                )
                print(
                    "[eiwam-rlbench] Put route-relative grasp residual "
                    "persisted to terminal offset "
                    f"delta={self.put_route_relative_grasp_delta.tolist()}",
                    flush=True,
                )
        self.put_route_relative_residual_steps += 1
        print(
            "[eiwam-rlbench] Put route-relative residual proposal "
            f"step={self.policy_step} route_index={target_index} "
            f"transition={'grasp' if grasp_transition else ('release' if release_transition else 'terminal')} "
            f"propagated={propagate_release} "
            f"pulse={self.put_route_relative_residual_steps} "
            f"translation={corrected[:3].tolist()} "
            f"rotation={corrected[3:6].tolist()} "
            f"residual_z={prediction['residual_normalized_action'].tolist()} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"experts={prediction['routes']}",
            flush=True,
        )
        return corrected.astype(np.float32)

    def _maybe_apply_put_carry_endpoint(
        self,
        ee_pose: np.ndarray,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> None:
        """Predict one carried-object-aware release endpoint from frozen vision."""
        expert = self.put_carry_endpoint_expert
        route = self.trajectory_route
        if (
            expert is None
            or self.put_carry_endpoint_applied
            or self.task_name != PUT_TASK
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
            or (
                self.args.trajectory_route_put_carry_endpoint_require_recovery
                and self.learned_contact_recovery_trigger_count <= 0
            )
        ):
            return
        selected = route.selected
        release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
        )
        if not release.size:
            return
        release_index = int(release[0])
        remaining = release_index - int(route.cursor)
        if not (
            int(self.args.trajectory_route_put_carry_endpoint_min_remaining)
            <= remaining
            <= int(self.args.trajectory_route_put_carry_endpoint_max_remaining)
        ):
            return
        features = self._dualview_frozen_features(images["focus"], images["wrist"])
        prediction = expert.predict(features, np.clip(remaining / 40.0, 0.0, 1.0))
        endpoint_delta = np.asarray(prediction["endpoint_delta"], np.float32)
        desired_endpoint = np.asarray(ee_pose[:3], np.float32) + endpoint_delta
        baseline_endpoint = selected.ee_pose[release_index, :3].copy()
        baseline_endpoint += route._offset_for_index(release_index)
        correction = desired_endpoint - baseline_endpoint
        correction_norm = float(np.linalg.norm(correction))
        accepted = bool(
            np.all(np.isfinite(correction))
            and correction_norm
            <= float(self.args.trajectory_route_put_carry_endpoint_max_correction)
            and float(prediction["visual_max_abs_z"])
            <= float(self.args.trajectory_route_put_carry_endpoint_max_visual_z)
        )
        if accepted:
            route.selected = replace(
                selected,
                final_translation_offset=(
                    selected.final_translation_offset + correction
                ).astype(np.float32),
            )
            if self.args.trajectory_route_put_carry_endpoint_replace_legacy_terminal:
                # A learned regrasp changes the umbrella-to-gripper transform.
                # The champion's fixed/live terminal corrections were calibrated
                # for an unrecovered grasp and would therefore double-correct the
                # endpoint.  Retire them only after this expert is accepted; all
                # ordinary trajectories retain the exact champion behaviour.
                route.put_grasp_transform_compensation.fill(0.0)
                route.put_online_tip_servo = False
                route.put_carry_tip_memory = False
                route.put_direct_tip_alignment = False
                route.put_release_visual_alignment = False
                route.put_release_visual_height_only = False
                route.put_release_route_handle_geometry = False
                route.put_visual_insertion_xy = None
                route.put_visual_insertion_z = None
            self.put_carry_endpoint_applied = True
        print(
            "[eiwam-rlbench] Put carry endpoint expert "
            f"accepted={accepted} step={self.policy_step} cursor={route.cursor} "
            f"remaining={remaining} delta={endpoint_delta.tolist()} "
            f"baseline={baseline_endpoint.tolist()} desired={desired_endpoint.tolist()} "
            f"correction={correction.tolist()} correction_norm={correction_norm:.6f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"experts={prediction['routes']}",
            flush=True,
        )

    def _maybe_apply_put_carry_pose(
        self,
        ee_pose: np.ndarray,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> None:
        """Predict a carried-object-aware release position and orientation."""
        expert = self.put_carry_pose_expert
        route = self.trajectory_route
        if (
            expert is None
            or self.put_carry_pose_applied
            or self.task_name != PUT_TASK
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
            or (
                self.args.trajectory_route_put_carry_pose_require_recovery
                and self.learned_contact_recovery_trigger_count <= 0
            )
        ):
            return
        selected = route.selected
        release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5) & (selected.gripper[1:] >= 0.5)
        )
        if not release.size:
            return
        release_index = int(release[0])
        remaining = release_index - int(route.cursor)
        if not (
            int(self.args.trajectory_route_put_carry_pose_min_remaining)
            <= remaining
            <= int(self.args.trajectory_route_put_carry_pose_max_remaining)
        ):
            return
        features = self._dualview_frozen_features(images["focus"], images["wrist"])
        prediction = expert.predict(
            features, np.clip(remaining / 40.0, 0.0, 1.0), ee_pose[:7]
        )
        endpoint_delta = np.asarray(prediction["endpoint_delta"], np.float32)
        rotation_delta = np.asarray(
            prediction["orientation_delta_rotvec"], np.float32
        )
        desired_endpoint = np.asarray(ee_pose[:3], np.float32) + endpoint_delta
        baseline_endpoint = selected.ee_pose[release_index, :3].copy()
        baseline_endpoint += route._offset_for_index(release_index)
        if self.args.trajectory_route_put_carry_pose_orientation_only:
            desired_endpoint = baseline_endpoint.copy()
        translation_correction = desired_endpoint - baseline_endpoint
        translation_norm = float(np.linalg.norm(translation_correction))
        current_orientation = np.asarray(ee_pose[3:7], np.float32)
        current_orientation /= max(float(np.linalg.norm(current_orientation)), 1e-8)
        desired_orientation = quaternion_multiply_xyzw(
            quaternion_from_rotvec_xyzw(rotation_delta), current_orientation
        )
        desired_orientation /= max(float(np.linalg.norm(desired_orientation)), 1e-8)
        baseline_orientation = route._orientation_for_index(release_index)
        orientation_correction = float(
            quaternion_angle_xyzw(
                desired_orientation[None], baseline_orientation[None]
            )[0]
        )
        accepted = bool(
            np.all(np.isfinite(translation_correction))
            and np.all(np.isfinite(desired_orientation))
            and translation_norm
            <= float(self.args.trajectory_route_put_carry_pose_max_correction)
            and orientation_correction
            <= float(self.args.trajectory_route_put_carry_pose_max_rotation)
            and float(prediction["visual_max_abs_z"])
            <= float(self.args.trajectory_route_put_carry_pose_max_visual_z)
        )
        if accepted:
            route.selected = replace(
                selected,
                final_translation_offset=(
                    selected.final_translation_offset + translation_correction
                ).astype(np.float32),
                final_orientation=desired_orientation.astype(np.float32),
            )
            if self.args.trajectory_route_put_carry_pose_replace_legacy_terminal:
                route.put_grasp_transform_compensation.fill(0.0)
                route.put_online_tip_servo = False
                route.put_carry_tip_memory = False
                route.put_direct_tip_alignment = False
                route.put_release_visual_alignment = False
                route.put_release_visual_height_only = False
                route.put_release_route_handle_geometry = False
                route.put_visual_insertion_xy = None
                route.put_visual_insertion_z = None
            self.put_carry_pose_applied = True
        print(
            "[eiwam-rlbench] Put carry SE(3) expert "
            f"accepted={accepted} step={self.policy_step} cursor={route.cursor} "
            f"remaining={remaining} endpoint_delta={endpoint_delta.tolist()} "
            f"rotation_delta={rotation_delta.tolist()} "
            f"orientation_only={self.args.trajectory_route_put_carry_pose_orientation_only} "
            f"translation_correction={translation_correction.tolist()} "
            f"translation_norm={translation_norm:.6f} "
            f"orientation_correction={orientation_correction:.6f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"experts={prediction['routes']}",
            flush=True,
        )

    def _apply_plug_dualview_precontact_planner(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Select one smooth terminal-route residual before socket contact."""
        expert = self.plug_dualview_delta_expert
        route = self.trajectory_route
        if (
            expert is None
            or not self.args.trajectory_route_plug_dualview_precontact_planner
            or self.plug_dualview_precontact_adjusted
            or self.task_name != "plug_charger_in_power_supply"
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
        ):
            return target
        selected = route.selected
        release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5)
            & (selected.gripper[1:] >= 0.5)
        )
        if not release.size:
            return target
        insertion_index = int(release[0])
        if not insertion_index - 20 <= int(target_index) <= insertion_index - 12:
            return target
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Plug precontact planner is missing initial RGB")

        entry_index = max(selected.alignment_index + 1, insertion_index - 16)
        insertion_position = selected.ee_pose[insertion_index, :3].copy()
        insertion_position += route._offset_for_index(insertion_index)
        entry_position = selected.ee_pose[entry_index, :3].copy()
        entry_position += route._offset_for_index(entry_index)
        direction = insertion_position - entry_position
        direction_norm = float(np.linalg.norm(direction))
        if not np.isfinite(direction_norm) or direction_norm <= 1e-6:
            return target
        direction /= direction_norm
        lateral = np.cross(
            np.asarray([0.0, 0.0, 1.0], dtype=np.float32), direction
        )
        if float(np.linalg.norm(lateral)) < 0.1:
            lateral = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        lateral /= max(float(np.linalg.norm(lateral)), 1e-8)
        vertical = np.cross(direction, lateral)
        vertical /= max(float(np.linalg.norm(vertical)), 1e-8)
        step = float(self.args.trajectory_route_plug_dualview_candidate_offset)
        candidate_specs = [(0.0, 0.0, 0.0)]
        for scale in (1.0, 2.0, 3.0, 4.0, 6.0):
            candidate_specs.extend(
                (
                    (scale * step, 0.0, 0.0),
                    (-scale * step, 0.0, 0.0),
                    (0.0, scale * step, 0.0),
                    (0.0, -scale * step, 0.0),
                )
            )
        for scale in (1.0, 2.0, 3.0):
            candidate_specs.extend(
                ((0.0, 0.0, scale * step), (0.0, 0.0, -scale * step))
            )
        for vertical_scale in (2.0, 3.0, 4.0, 6.0):
            for axial_scale in (1.0, 2.0):
                for vertical_sign in (-1.0, 1.0):
                    for axial_sign in (-1.0, 1.0):
                        candidate_specs.append(
                            (
                                0.0,
                                vertical_sign * vertical_scale * step,
                                axial_sign * axial_scale * step,
                            )
                        )
        offsets = [
            lateral_m * lateral + vertical_m * vertical + axial_m * direction
            for lateral_m, vertical_m, axial_m in candidate_specs
        ]
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        base_chunk = build_transformed_route_action_chunk(
            route,
            self.action_adapter,
            self.normalizer,
            int(target_index),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        base_actions = self.normalizer.denormalize_actions(
            base_chunk.reshape(expert.horizon, 7)
        )
        ranked = []
        for candidate_index, (offset, candidate_spec) in enumerate(
            zip(offsets, candidate_specs)
        ):
            actions = np.asarray(base_actions, np.float32).copy()
            actions[:, :3] += offset[None] / float(expert.horizon)
            normalized = self.normalizer.normalize_actions(actions).reshape(-1)
            prediction = expert.predict(visual_input, normalized)
            phase_probability = np.asarray(
                prediction["phase_probability"], np.float32
            )
            score = (
                1.5 * float(prediction["release_probability"])
                + float(phase_probability[1])
                - 0.02 * float(prediction["action_fraction_abs_z_gt_3"])
                - 0.001 * float(prediction["action_max_abs_z"])
            )
            ranked.append(
                (score, candidate_index, offset, prediction, candidate_spec)
            )
        ranked.sort(key=lambda row: (-row[0], row[1]))
        best_score = float(ranked[0][0])
        near_optimal = [
            row
            for row in ranked
            if (
                float(row[4][1]) > 0.0
                and float(row[4][2]) > 0.0
                and float(row[0]) >= best_score - 0.010
            )
        ]
        chosen = (
            min(
                near_optimal,
                key=lambda row: (float(np.linalg.norm(row[2])), -float(row[0])),
            )
            if near_optimal
            else next((row for row in ranked if row[1] != 0), ranked[0])
        )
        old_offset = route._offset_for_index(int(target_index)).copy()
        route.selected = replace(
            selected,
            final_translation_offset=(
                selected.final_translation_offset + chosen[2]
            ).astype(np.float32),
        )
        new_offset = route._offset_for_index(int(target_index)).copy()
        adjusted = np.asarray(target, np.float32).copy()
        adjusted[:3] += new_offset - old_offset
        self.plug_dualview_precontact_adjusted = True
        print(
            "[eiwam-rlbench] Plug dual-view precontact residual selected "
            f"step={self.policy_step} route_index={target_index} "
            f"candidate={int(chosen[1])} score={float(chosen[0]):.6f} "
            f"release_p={float(chosen[3]['release_probability']):.4f} "
            f"residual={chosen[2].tolist()} ranking="
            + str(
                [
                    (int(row[1]), round(float(row[0]), 6))
                    for row in ranked
                ]
            ),
            flush=True,
        )
        return adjusted

    def _apply_plug_dualview_candidate_planner(
        self,
        target: np.ndarray,
        target_index: int,
        current_pose: np.ndarray,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Rank bounded socket-plane corrections with the frozen world expert.

        The trigger uses only policy-visible EE pose and route progress.  The
        candidate set is symmetric in the demonstrated insertion frame; no
        simulator object pose, reward, success label, or validation trajectory
        is available to this planner.
        """
        expert = self.plug_dualview_delta_expert
        route = self.trajectory_route
        if (
            expert is None
            or not self.args.trajectory_route_plug_dualview_candidate_planner
            or self.task_name != "plug_charger_in_power_supply"
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
        ):
            return target
        selected = route.selected
        # Once bounded retract/reinsert execution starts, keep the ordering
        # chosen from the original blocked observation fixed for the episode.
        # Re-ranking on intermediate retract frames would change candidate
        # identity underneath the state machine.
        if route.plug_insertion_search_phase is not None:
            return target
        release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5)
            & (selected.gripper[1:] >= 0.5)
        )
        if not release.size:
            return target
        insertion_index = int(release[0])
        position_error = float(
            np.linalg.norm(np.asarray(target[:3]) - np.asarray(current_pose[:3]))
        )
        near_terminal = int(target_index) >= insertion_index - 4
        blocked = position_error > 0.012 and float(target[7]) < 0.5
        if not near_terminal or not blocked:
            self.plug_dualview_candidate_last_index = None
            self.plug_dualview_candidate_stall_count = 0
            self.plug_dualview_ranked_offsets = []
            return target
        if self.plug_dualview_candidate_last_index == int(target_index):
            self.plug_dualview_candidate_stall_count += 1
        else:
            self.plug_dualview_candidate_last_index = int(target_index)
            self.plug_dualview_candidate_stall_count = 1
            self.plug_dualview_ranked_offsets = []
        trigger_steps = int(
            self.args.trajectory_route_plug_dualview_candidate_stall_steps
        )
        if self.plug_dualview_candidate_stall_count < trigger_steps:
            return target
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Plug candidate planner is missing initial RGB")

        if not self.plug_dualview_ranked_offsets:
            def transformed_position(index: int) -> np.ndarray:
                index = min(max(int(index), 0), len(selected.ee_pose) - 1)
                value = selected.ee_pose[index, :3].copy()
                value += route._offset_for_index(index)
                return value

            entry_index = max(selected.alignment_index + 1, insertion_index - 16)
            direction = transformed_position(insertion_index) - transformed_position(
                entry_index
            )
            direction_norm = float(np.linalg.norm(direction))
            if not np.isfinite(direction_norm) or direction_norm <= 1e-6:
                return target
            direction /= direction_norm
            lateral = np.cross(
                np.asarray([0.0, 0.0, 1.0], dtype=np.float32), direction
            )
            if float(np.linalg.norm(lateral)) < 0.1:
                lateral = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
            lateral /= max(float(np.linalg.norm(lateral)), 1e-8)
            vertical = np.cross(direction, lateral)
            vertical /= max(float(np.linalg.norm(vertical)), 1e-8)
            step = float(self.args.trajectory_route_plug_dualview_candidate_offset)
            candidate_specs = [(0.0, 0.0, 0.0)]
            for scale in (1.0, 2.0, 3.0, 4.0, 6.0):
                candidate_specs.extend(
                    (
                        (scale * step, 0.0, 0.0),
                        (-scale * step, 0.0, 0.0),
                        (0.0, scale * step, 0.0),
                        (0.0, -scale * step, 0.0),
                    )
                )
            offsets = [
                lateral_m * lateral + vertical_m * vertical
                for lateral_m, vertical_m, _ in candidate_specs
            ]
            current = self._dualview_frozen_features(
                images["focus"], images["wrist"]
            )
            initial = self._dualview_frozen_features(
                self.initial_front, self.initial_wrist
            )
            visual_input = np.concatenate(
                (current.reshape(-1), (current - initial).reshape(-1))
            ).astype(np.float32)
            base_chunk = build_transformed_route_action_chunk(
                route,
                self.action_adapter,
                self.normalizer,
                max(int(target_index) - 1, 0),
                horizon=expert.horizon,
                frame_interval=self.frame_interval,
            )
            base_actions = self.normalizer.denormalize_actions(
                base_chunk.reshape(expert.horizon, 7)
            )
            ranked = []
            for candidate_index, (offset, candidate_spec) in enumerate(
                zip(offsets, candidate_specs)
            ):
                actions = np.asarray(base_actions, np.float32).copy()
                # The candidate is a one-step socket-plane correction followed
                # by the unmodified demonstrated action continuation.
                actions[0, :3] += offset
                normalized = self.normalizer.normalize_actions(actions).reshape(-1)
                prediction = expert.predict(visual_input, normalized)
                phase_probability = np.asarray(
                    prediction["phase_probability"], np.float32
                )
                score = (
                    1.5 * float(prediction["release_probability"])
                    + float(phase_probability[1])
                    - 0.02 * float(prediction["action_fraction_abs_z_gt_3"])
                    - 0.001 * float(prediction["action_max_abs_z"])
                )
                ranked.append(
                    (
                        score,
                        candidate_index,
                        offset.copy(),
                        prediction,
                        candidate_spec,
                    )
                )
            # Candidate zero is retained as evidence in the log but is not a
            # recovery action: if it ranks first, the best non-zero proposal is
            # still tried only after the policy-visible stall trigger.
            ranked.sort(key=lambda row: (-row[0], row[1]))
            learned_search_candidates = tuple(
                row[4] for row in ranked if int(row[1]) != 0
            )
            route.set_plug_insertion_ranked_candidates(
                learned_search_candidates
            )
            self.plug_dualview_ranked_offsets = [
                row[2] for row in ranked if row[1] != 0
            ]
            print(
                "[eiwam-rlbench] Plug dual-view candidate ranking "
                f"step={self.policy_step} route_index={target_index} "
                f"position_error={position_error:.4f} ranking="
                + str(
                    [
                        {
                            "candidate": int(row[1]),
                            "score": round(float(row[0]), 6),
                            "release_p": round(
                                float(row[3]["release_probability"]), 6
                            ),
                            "phase": int(row[3]["phase"]),
                            "offset": row[2].round(6).tolist(),
                        }
                        for row in ranked
                    ]
                ),
                flush=True,
            )
            if route.plug_insertion_search:
                print(
                    "[eiwam-rlbench] Plug dual-view ranking installed for "
                    "retract/reinsert search candidates="
                    f"{list(learned_search_candidates)}",
                    flush=True,
                )
        if route.plug_insertion_search:
            # The route controller executes the learned ordering with bounded
            # retract/reinsert phases; direct contact sliding is intentionally
            # disabled when that safer recovery is active.
            return target
        if not self.plug_dualview_ranked_offsets:
            return target
        hold_steps = int(
            self.args.trajectory_route_plug_dualview_candidate_hold_steps
        )
        rank = min(
            (self.plug_dualview_candidate_stall_count - trigger_steps)
            // hold_steps,
            len(self.plug_dualview_ranked_offsets) - 1,
        )
        offset = self.plug_dualview_ranked_offsets[int(rank)]
        corrected = np.asarray(target, np.float32).copy()
        corrected[:3] += offset
        if (
            self.plug_dualview_candidate_stall_count == trigger_steps
            or (self.plug_dualview_candidate_stall_count - trigger_steps)
            % hold_steps
            == 0
        ):
            print(
                "[eiwam-rlbench] Plug dual-view candidate applied "
                f"step={self.policy_step} rank={int(rank)} "
                f"offset={offset.tolist()}",
                flush=True,
            )
        return corrected

    def _apply_plug_dualview_delta_release_gate(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Require learned visual-dynamics evidence before releasing a plug."""
        expert = self.plug_dualview_delta_expert
        if (
            expert is None
            or self.task_name != "plug_charger_in_power_supply"
            or self.trajectory_route is None
            or self.trajectory_route.selected is None
            or float(current_gripper) >= 0.5
            or float(target[7]) < 0.5
        ):
            return target
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Plug dual-view gate is missing the initial RGB pair")
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        action_chunk = build_transformed_route_action_chunk(
            self.trajectory_route,
            self.action_adapter,
            self.normalizer,
            max(int(target_index) - 1, 0),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        prediction = expert.predict(visual_input, action_chunk)
        ready = (
            int(prediction["phase"]) == 1
            and float(prediction["release_probability"])
            >= float(self.args.trajectory_route_plug_dualview_release_threshold)
        )
        print(
            "[eiwam-rlbench] Plug dual-view world-action release evidence "
            f"step={self.policy_step} route_index={target_index} "
            f"phase={prediction['phase']} "
            f"phase_p={prediction['phase_probability'].tolist()} "
            f"release_p={prediction['release_probability']:.4f} "
            f"delta_norm={prediction['future_delta_norm']:.4f} "
            f"visual_mean_abs_z={prediction['visual_mean_abs_z']:.3f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"action_mean_abs_z={prediction['action_mean_abs_z']:.3f} "
            f"action_max_abs_z={prediction['action_max_abs_z']:.3f} "
            f"experts={prediction['routes']} ready={ready}",
            flush=True,
        )
        if ready:
            self.plug_dualview_release_block_count = 0
            return target
        self.plug_dualview_release_block_count += 1
        if self.plug_dualview_release_block_count > int(
            self.args.trajectory_route_plug_dualview_max_block_steps
        ):
            print(
                "[eiwam-rlbench] Plug dual-view release fail-safe reached; "
                "preserving the accepted route action",
                flush=True,
            )
            return target
        guarded = target.copy()
        guarded[7] = 0.0
        return guarded

    def _plug_dualview_action_proposal(
        self,
        target: np.ndarray,
        target_index: int,
        current_pose: np.ndarray,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Generate a terminal micro-action from the tiny world-action head."""
        expert = self.plug_dualview_delta_expert
        route = self.trajectory_route
        if (
            expert is None
            or not self.args.trajectory_route_plug_dualview_action_head
            or self.task_name != "plug_charger_in_power_supply"
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
            or float(target[7]) >= 0.5
        ):
            return None
        selected = route.selected
        release = np.flatnonzero(
            (selected.gripper[:-1] < 0.5)
            & (selected.gripper[1:] >= 0.5)
        )
        if not release.size or int(target_index) < int(release[0]) - 4:
            self.plug_dualview_action_last_index = None
            self.plug_dualview_action_stall_count = 0
            self.plug_dualview_action_steps = 0
            return None
        position_error = float(
            np.linalg.norm(np.asarray(target[:3]) - np.asarray(current_pose[:3]))
        )
        if position_error <= 0.012:
            self.plug_dualview_action_last_index = None
            self.plug_dualview_action_stall_count = 0
            self.plug_dualview_action_steps = 0
            return None
        if self.plug_dualview_action_last_index == int(target_index):
            self.plug_dualview_action_stall_count += 1
        else:
            self.plug_dualview_action_last_index = int(target_index)
            self.plug_dualview_action_stall_count = 1
            self.plug_dualview_action_steps = 0
        if self.plug_dualview_action_stall_count < int(
            self.args.trajectory_route_plug_dualview_action_stall_steps
        ):
            return None
        if self.plug_dualview_action_steps >= int(
            self.args.trajectory_route_plug_dualview_action_max_steps
        ):
            return None
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("Plug action head is missing initial RGB")
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        action_chunk = build_transformed_route_action_chunk(
            route,
            self.action_adapter,
            self.normalizer,
            max(int(target_index) - 1, 0),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        prediction = expert.predict(visual_input, action_chunk)
        proposed_normalized = prediction.get("proposed_normalized_action")
        if proposed_normalized is None:
            raise RuntimeError("Plug checkpoint has no action proposal head")
        proposed = self.normalizer.denormalize_actions(
            np.asarray(proposed_normalized, np.float32).reshape(1, 7)
        )[0]
        if not np.all(np.isfinite(proposed)):
            raise RuntimeError("Plug world-action head emitted non-finite action")
        proposed[6] = 0.0
        max_step = float(self.args.trajectory_route_plug_dualview_action_max_step)
        magnitude = float(np.linalg.norm(proposed[:3]))
        if magnitude > max_step:
            proposed[:3] *= max_step / magnitude
        self.plug_dualview_action_steps += 1
        print(
            "[eiwam-rlbench] Plug dual-view world-action proposal "
            f"step={self.policy_step} route_index={target_index} "
            f"position_error={position_error:.4f} "
            f"translation={proposed[:3].tolist()} "
            f"rotation={proposed[3:6].tolist()} "
            f"phase={prediction['phase']} "
            f"release_p={prediction['release_probability']:.4f} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"action_max_abs_z={prediction['action_max_abs_z']:.3f} "
            f"experts={prediction['routes']}",
            flush=True,
        )
        return proposed.astype(np.float32)

    def _open_fridge_dualview_action_proposal(
        self,
        target: np.ndarray,
        target_index: int,
        current_gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Predict a bounded pull direction during a policy-visible stall."""
        expert = self.open_fridge_dualview_delta_expert
        route = self.trajectory_route
        stall = max(
            int(self.trajectory_route_observation_progress_stall_count),
            int(self.trajectory_route_observation_progress_cursor_stall_count),
        )
        if (
            expert is None
            or not self.args.trajectory_route_open_fridge_dualview_action_head
            or self.task_name != "open_fridge"
            or route is None
            or route.selected is None
            or float(current_gripper) >= 0.5
            or float(target[7]) >= 0.5
            or stall
            < int(self.args.trajectory_route_open_fridge_dualview_action_stall_steps)
            or self.open_fridge_dualview_action_steps
            >= int(self.args.trajectory_route_open_fridge_dualview_action_max_steps)
        ):
            return None
        allowed_routes = frozenset(
            int(index)
            for index in self.args.trajectory_route_open_fridge_dualview_action_route_indices
        )
        if allowed_routes:
            selected_route_index = trajectory_episode_index(route.selected.path)
            if selected_route_index not in allowed_routes:
                return None
        if self.initial_front is None or self.initial_wrist is None:
            raise RuntimeError("OpenFridge action head is missing initial RGB")
        current = self._dualview_frozen_features(images["focus"], images["wrist"])
        initial = self._dualview_frozen_features(
            self.initial_front, self.initial_wrist
        )
        visual_input = np.concatenate(
            (current.reshape(-1), (current - initial).reshape(-1))
        ).astype(np.float32)
        action_chunk = build_transformed_route_action_chunk(
            route,
            self.action_adapter,
            self.normalizer,
            max(int(target_index) - 1, 0),
            horizon=expert.horizon,
            frame_interval=self.frame_interval,
        )
        prediction = expert.predict(visual_input, action_chunk)
        proposed_normalized = prediction.get("proposed_normalized_action")
        if proposed_normalized is None:
            raise RuntimeError("OpenFridge checkpoint has no action proposal head")
        proposed = self.normalizer.denormalize_actions(
            np.asarray(proposed_normalized, np.float32).reshape(1, 7)
        )[0]
        disagreement = 0.0
        secondary = self.open_fridge_dualview_delta_expert_secondary
        if secondary is not None:
            secondary_prediction = secondary.predict(visual_input, action_chunk)
            secondary_normalized = secondary_prediction.get(
                "proposed_normalized_action"
            )
            if secondary_normalized is None:
                raise RuntimeError(
                    "secondary OpenFridge checkpoint has no action proposal head"
                )
            secondary_action = self.normalizer.denormalize_actions(
                np.asarray(secondary_normalized, np.float32).reshape(1, 7)
            )[0]
            disagreement = float(
                np.linalg.norm(proposed[:3] - secondary_action[:3])
            )
            maximum_disagreement = float(
                self.args.trajectory_route_open_fridge_dualview_action_max_disagreement
            )
            print(
                "[eiwam-rlbench] OpenFridge action ensemble disagreement "
                f"step={self.policy_step} translation_m={disagreement:.6f} "
                f"maximum_m={maximum_disagreement:.6f}",
                flush=True,
            )
            if maximum_disagreement > 0.0 and disagreement > maximum_disagreement:
                return None
        counterfactual_gain = 0.0
        if self.args.trajectory_route_open_fridge_counterfactual_gate:
            start_index = max(int(target_index) - 1, 0)
            future_index = min(
                start_index + int(expert.frame_span),
                len(route.selected.ee_pose) - 1,
            )
            cache_key = (str(route.selected.path), start_index)
            demonstrated_delta = self.open_fridge_counterfactual_cache.get(cache_key)
            if demonstrated_delta is None:
                with np.load(route.selected.path, allow_pickle=False) as route_data:
                    route_current = self._dualview_frozen_features(
                        route_data["front_rgb"][start_index],
                        route_data["wrist_rgb"][start_index],
                    )
                    route_future = self._dualview_frozen_features(
                        route_data["front_rgb"][future_index],
                        route_data["wrist_rgb"][future_index],
                    )
                demonstrated_delta = (
                    route_future - route_current
                ).reshape(-1).astype(np.float32)
                self.open_fridge_counterfactual_cache[cache_key] = demonstrated_delta
            counterfactual_chunk = action_chunk.copy()
            counterfactual_chunk[:7] = np.asarray(
                proposed_normalized, dtype=np.float32
            ).reshape(7)
            counterfactual_prediction = expert.predict(
                visual_input, counterfactual_chunk
            )
            baseline_error = float(np.mean(np.abs(
                np.asarray(prediction["future_delta"], dtype=np.float32)
                - demonstrated_delta
            )))
            counterfactual_error = float(np.mean(np.abs(
                np.asarray(
                    counterfactual_prediction["future_delta"], dtype=np.float32
                )
                - demonstrated_delta
            )))
            counterfactual_gain = baseline_error - counterfactual_error
            minimum_gain = float(
                self.args.trajectory_route_open_fridge_counterfactual_min_gain
            )
            print(
                "[eiwam-rlbench] OpenFridge counterfactual latent gate "
                f"step={self.policy_step} baseline_mae={baseline_error:.6f} "
                f"candidate_mae={counterfactual_error:.6f} "
                f"gain={counterfactual_gain:.6f} minimum={minimum_gain:.6f}",
                flush=True,
            )
            if counterfactual_gain < minimum_gain:
                return None
        if not np.all(np.isfinite(proposed)):
            raise RuntimeError("OpenFridge world-action head emitted non-finite action")
        proposed[6] = 0.0
        max_step = float(
            self.args.trajectory_route_open_fridge_dualview_action_max_step
        )
        magnitude = float(np.linalg.norm(proposed[:3]))
        if magnitude > max_step:
            proposed[:3] *= max_step / magnitude
        self.open_fridge_dualview_action_steps += 1
        print(
            "[eiwam-rlbench] OpenFridge dual-view world-action proposal "
            f"step={self.policy_step} route_index={target_index} stall={stall} "
            f"pulse={self.open_fridge_dualview_action_steps} "
            f"translation={proposed[:3].tolist()} "
            f"rotation={proposed[3:6].tolist()} "
            f"phase={prediction['phase']} "
            f"visual_max_abs_z={prediction['visual_max_abs_z']:.3f} "
            f"action_max_abs_z={prediction['action_max_abs_z']:.3f} "
            f"ensemble_disagreement_m={disagreement:.6f} "
            f"counterfactual_gain={counterfactual_gain:.6f} "
            f"experts={prediction['routes']}",
            flush=True,
        )
        return proposed.astype(np.float32)

    def _visual_recovery_latent(
        self, ee_pose: np.ndarray, gripper: float
    ) -> tuple[np.ndarray | None, float | None, float | None, float | None, float | None]:
        visual = self._current_visual_feature()
        visual_weight = float(self.args.visual_recovery_visual_weight)
        if visual_weight < 0.0:
            visual_weight = self.visual_recovery_visual_weights.get(
                self.task_name or "", 0.04
            )
        target, distance, angle, visual_distance, progress = visual_contact_recovery_target(
            self.task_name,
            ee_pose,
            gripper,
            visual,
            self.visual_recovery,
            self.args.visual_recovery_max_distance,
            self.args.visual_recovery_max_step,
            self.args.visual_recovery_orientation_weight,
            visual_weight,
            self.args.visual_recovery_pose_candidates,
            self.args.visual_recovery_neighbors,
            self.visual_recovery_progress,
            self.args.visual_recovery_progress_slack,
        )
        if target is None:
            return None, distance, angle, visual_distance, progress
        latent = self.action_adapter.absolute_action_to_latent(target, ee_pose)
        if not self.args.visual_recovery_use_expert_gripper:
            latent[6] = float(gripper)
        return latent.astype(np.float32), distance, angle, visual_distance, progress

    def _contact_recovery_latent(
        self, ee_pose: np.ndarray, gripper: float
    ) -> tuple[np.ndarray | None, float | None, float | None, float | None]:
        route = self.contact_recovery.get(self.task_name or "", {})
        if "ee_quat" in route:
            target, distance, angle, progress = contact_recovery_target(
                self.task_name,
                ee_pose,
                gripper,
                self.contact_recovery,
                self.args.contact_recovery_max_distance,
                self.args.contact_recovery_max_step,
                self.args.contact_recovery_orientation_weight,
                self.args.contact_recovery_neighbors,
                self.contact_recovery_progress,
                self.args.contact_recovery_progress_slack,
            )
            if target is None:
                return None, distance, angle, progress
            latent = self.action_adapter.absolute_action_to_latent(target, ee_pose)
            if not self.args.contact_recovery_use_expert_gripper:
                latent[6] = float(gripper)
            return latent.astype(np.float32), distance, angle, progress
        delta, distance = contact_recovery_delta(
            self.task_name,
            ee_pose[:3],
            gripper,
            self.contact_recovery,
            self.args.contact_recovery_max_distance,
            self.args.contact_recovery_max_step,
            self.args.contact_recovery_neighbors,
        )
        if delta is None:
            return None, distance, None, None
        latent = np.zeros(7, dtype=np.float32)
        latent[:3] = delta
        latent[6] = float(gripper)
        return latent, distance, None, None

    def _anchor_trajectory_route_from_observation(
        self,
        ee_pose: np.ndarray,
        gripper: float,
        images: dict[str, np.ndarray],
    ) -> None:
        """Bound route phase using a nested-train-only live RGB-D estimate."""
        estimator = self.trajectory_route_observation_progress_by_task.get(
            self.task_name, self.trajectory_route_observation_progress
        )
        route = self.trajectory_route
        if (
            estimator is None
            or route is None
            or route.selected is None
            or self.task_name not in self.trajectory_route_observation_progress_tasks
        ):
            return
        if (
            route.alternate_reset_active
            and self.task_name
            in self.args.trajectory_route_observation_progress_reset_on_alternate_tasks
        ):
            # A newly selected route has its own phase origin.  Carrying the
            # previous route's latched progress across the return-to-start
            # motion can jump the replacement route directly into contact.
            self.trajectory_route_observation_progress_value = None
            self.trajectory_route_observation_progress_best_value = None
            self.trajectory_route_observation_progress_stall_count = 0
            self.trajectory_route_observation_progress_last_cursor = None
            self.trajectory_route_observation_progress_cursor_stall_count = 0
            self.trajectory_route_progress_splice_loss_count = 0
            return
        route_cursor = int(route.cursor)
        if self.trajectory_route_observation_progress_last_cursor is None:
            self.trajectory_route_observation_progress_cursor_stall_count = 0
        elif route_cursor > int(
            self.trajectory_route_observation_progress_last_cursor
        ):
            self.trajectory_route_observation_progress_cursor_stall_count = 0
        else:
            self.trajectory_route_observation_progress_cursor_stall_count += 1
        self.trajectory_route_observation_progress_last_cursor = route_cursor
        if "front_points" not in images or "wrist_points" not in images:
            raise ValueError(
                "trajectory observation progress requires front+wrist RGB-D points"
            )
        raw_state = np.concatenate((ee_pose[:7], [float(gripper)])).astype(
            np.float32
        )
        point_features = build_point_route_features(
            images["focus"],
            images["wrist"],
            images["front_points"],
            images["wrist_points"],
            ee_pose[:3],
            int(
                self.trajectory_route_observation_progress_grid_size_by_task.get(
                    self.task_name,
                    self.trajectory_route_observation_progress_grid_size,
                )
            ),
        )
        task_index = torch.tensor([self.task_index], device=self.device)
        progress_logit = estimator(
            torch.from_numpy(point_features).unsqueeze(0).to(self.device),
            torch.from_numpy(raw_state).unsqueeze(0).to(self.device),
            task_index,
        )
        observed = float(torch.sigmoid(progress_logit)[0].cpu())
        self.trajectory_route_observation_progress_raw_value = observed
        previous_progress = self.trajectory_route_observation_progress_value
        if previous_progress is None:
            progress = min(
                observed,
                float(self.args.trajectory_route_observation_progress_max_advance),
            )
            self.trajectory_route_observation_progress_best_value = progress
            self.trajectory_route_observation_progress_stall_count = 0
        else:
            progress = advance_observation_progress(
                previous_progress,
                observed,
                self.args.trajectory_route_observation_progress_max_advance,
            )
            best_progress = float(
                self.trajectory_route_observation_progress_best_value
                if self.trajectory_route_observation_progress_best_value is not None
                else previous_progress
            )
            if progress >= (
                best_progress
                + self.args.trajectory_route_observation_progress_stall_min_delta
            ):
                self.trajectory_route_observation_progress_best_value = progress
                self.trajectory_route_observation_progress_stall_count = 0
            else:
                self.trajectory_route_observation_progress_stall_count += 1
        self.trajectory_route_observation_progress_value = progress

        if (
            getattr(
                self.args,
                "trajectory_route_open_fridge_progress_splice_contact_loss_fallback",
                False,
            )
            and route.open_fridge_progress_route_splice_active
        ):
            loss_margin = max(0.0, float(progress) - float(observed))
            loss_threshold = float(
                self.args.trajectory_route_open_fridge_progress_splice_contact_loss_threshold
            )
            self.trajectory_route_progress_splice_loss_count = (
                self.trajectory_route_progress_splice_loss_count + 1
                if loss_margin >= loss_threshold
                else 0
            )
            if (
                self.trajectory_route_progress_splice_loss_count
                >= self.args.trajectory_route_open_fridge_progress_splice_contact_loss_window
                and route.restart_open_fridge_spliced_route_for_contact_loss()
            ):
                print(
                    "[eiwam-rlbench] visual progress confirmed contact loss "
                    f"task={self.task_name} step={self.policy_step} "
                    f"latched={progress:.3f} observed={observed:.3f} "
                    f"margin={loss_margin:.3f}",
                    flush=True,
                )
                self.trajectory_route_observation_progress_value = None
                self.trajectory_route_observation_progress_best_value = None
                self.trajectory_route_observation_progress_stall_count = 0
                self.trajectory_route_observation_progress_last_cursor = None
                self.trajectory_route_observation_progress_cursor_stall_count = 0
                self.trajectory_route_progress_splice_loss_count = 0
                return
        else:
            self.trajectory_route_progress_splice_loss_count = 0

        progress_stall_route_mask = frozenset(
            int(index)
            for index in (
                self.args
                .trajectory_route_observation_progress_stall_recovery_route_indices
            )
        )
        cursor_stall_route_mask = frozenset(
            int(index)
            for index in (
                self.args
                .trajectory_route_observation_progress_cursor_stall_recovery_route_indices
            )
        )
        progress_stall_recovery = (
            self.args.trajectory_route_observation_progress_stall_recovery
            and (
                not self.args.trajectory_route_observation_progress_stall_recovery_tasks
                or self.task_name
                in self.args.trajectory_route_observation_progress_stall_recovery_tasks
            )
            and self.policy_step
            >= self.trajectory_route_observation_progress_stall_min_step_by_task.get(
                self.task_name,
                self.args.trajectory_route_observation_progress_stall_min_step,
            )
            and self.trajectory_route_observation_progress_stall_count
            >= self.args.trajectory_route_observation_progress_stall_window
            and (
                not progress_stall_route_mask
                or trajectory_episode_index(route.selected.path)
                in progress_stall_route_mask
            )
        )
        cursor_stall_recovery = (
            self.args.trajectory_route_observation_progress_cursor_stall_recovery
            and (
                not self.args.trajectory_route_observation_progress_cursor_stall_recovery_tasks
                or self.task_name
                in self.args.trajectory_route_observation_progress_cursor_stall_recovery_tasks
            )
            and self.policy_step
            >= self.trajectory_route_observation_progress_stall_min_step_by_task.get(
                self.task_name,
                self.args.trajectory_route_observation_progress_stall_min_step,
            )
            and self.trajectory_route_observation_progress_cursor_stall_count
            >= self.args.trajectory_route_observation_progress_cursor_stall_window
            and observed
            < self.trajectory_route_observation_progress_incomplete_threshold_by_task.get(
                self.task_name,
                self.args.trajectory_route_observation_progress_incomplete_threshold,
            )
            and (
                not cursor_stall_route_mask
                or trajectory_episode_index(route.selected.path)
                in cursor_stall_route_mask
            )
        )
        stalled = progress_stall_recovery or cursor_stall_recovery
        if (
            stalled
            and self.task_name == "open_fridge"
            and self.args.trajectory_route_open_fridge_visual_tangent_recovery
            and not self.open_fridge_visual_tangent_recovery_used
            and float(gripper) < 0.5
            and float(progress)
            >= self.args.trajectory_route_open_fridge_visual_tangent_min_progress
        ):
            self.open_fridge_visual_tangent_steps_remaining = int(
                self.args.trajectory_route_open_fridge_visual_tangent_steps
            )
            self.open_fridge_visual_tangent_recovery_used = True
            self.trajectory_route_observation_progress_stall_count = 0
            self.trajectory_route_observation_progress_cursor_stall_count = 0
            print(
                "[eiwam-rlbench] open-fridge visual tangent recovery activated "
                f"step={self.policy_step} progress={progress:.3f} "
                f"observed={observed:.3f} "
                f"steps={self.open_fridge_visual_tangent_steps_remaining}",
                flush=True,
            )
            return
        if (
            stalled
            and getattr(
                self.args,
                "trajectory_route_open_fridge_progress_route_splice",
                False,
            )
            and route.activate_open_fridge_progress_route_splice(
                ee_pose, progress, gripper
            )
        ):
            reason = "cursor" if cursor_stall_recovery else "progress"
            print(
                "[eiwam-rlbench] observation-progress stall spliced next "
                f"train-only route task={self.task_name} step={self.policy_step} "
                f"reason={reason} observed={observed:.3f} "
                f"previous={previous_progress:.3f}",
                flush=True,
            )
            self.trajectory_route_observation_progress_value = progress
            self.trajectory_route_observation_progress_best_value = progress
            self.trajectory_route_observation_progress_stall_count = 0
            self.trajectory_route_observation_progress_last_cursor = int(route.cursor)
            self.trajectory_route_observation_progress_cursor_stall_count = 0
            self.trajectory_route_progress_splice_loss_count = 0
            return
        if (
            stalled
            and getattr(
                self.args,
                "trajectory_route_open_fridge_relative_stall_rebase",
                False,
            )
            and route.activate_open_fridge_relative_stall_rebase(ee_pose)
        ):
            reason = "cursor" if cursor_stall_recovery else "progress"
            print(
                "[eiwam-rlbench] observation-progress stall rebased current "
                f"train-only route task={self.task_name} step={self.policy_step} "
                f"reason={reason} observed={observed:.3f} "
                f"previous={previous_progress:.3f}",
                flush=True,
            )
            self.trajectory_route_observation_progress_stall_count = 0
            self.trajectory_route_observation_progress_last_cursor = int(route.cursor)
            self.trajectory_route_observation_progress_cursor_stall_count = 0
            return
        if stalled and route._activate_next_generic_route():
            reason = "cursor" if cursor_stall_recovery else "progress"
            print(
                "[eiwam-rlbench] observation-progress stall activated next "
                f"train-only route task={self.task_name} step={self.policy_step} "
                f"reason={reason} observed={observed:.3f} "
                f"previous={previous_progress:.3f}",
                flush=True,
            )
            self.trajectory_route_observation_progress_value = None
            self.trajectory_route_observation_progress_best_value = None
            self.trajectory_route_observation_progress_stall_count = 0
            self.trajectory_route_observation_progress_last_cursor = 0
            self.trajectory_route_observation_progress_cursor_stall_count = 0
            return

        if (
            not self.args.trajectory_route_observation_progress_anchor
            or (
                self.args.trajectory_route_observation_progress_anchor_tasks
                and self.task_name
                not in self.args.trajectory_route_observation_progress_anchor_tasks
            )
        ):
            return

        trajectory = route.selected.ee_pose
        previous_cursor = int(route.cursor)
        anchor = int(round(progress * max(0, len(trajectory) - 1)))
        slack = int(self.args.trajectory_route_observation_progress_slack_frames)
        lower = max(0, anchor - slack)
        upper = min(len(trajectory) - 1, anchor + slack)
        candidate = min(max(previous_cursor, lower), upper)
        # Never let a visual phase jump bypass a still-unexecuted gripper event.
        gripper_route = np.asarray(route.selected.gripper, dtype=np.float32)
        transitions = np.flatnonzero(
            np.abs(np.diff(gripper_route)) >= 0.5
        ) + 1
        live_state = float(gripper >= 0.5)
        forward_only_requested = (
            self.task_name
            in self.args.trajectory_route_observation_progress_forward_only_tasks
        )
        route_mask = frozenset(
            int(index)
            for index in self.args.trajectory_route_observation_progress_forward_only_route_indices
        )
        forward_only = forward_only_requested and (
            not route_mask
            or trajectory_episode_index(route.selected.path) in route_mask
        )
        if (
            self.task_name
            in self.args.trajectory_route_observation_progress_postrelease_forward_only_tasks
            and completed_gripper_close_open(
                gripper_route, previous_cursor, live_state
            )
        ):
            forward_only = True
        unconstrained_candidate = int(candidate)
        candidate = stabilize_observation_progress_anchor(
            previous_cursor, candidate, forward_only
        )
        if forward_only and candidate != unconstrained_candidate:
            print(
                "[eiwam-rlbench] observation-progress rewind suppressed "
                f"task={self.task_name} cursor={previous_cursor} "
                f"proposed={unconstrained_candidate}",
                flush=True,
            )
        transition_floor = max(0, min(previous_cursor, candidate) - slack)
        for transition in transitions:
            transition = int(transition)
            if transition < transition_floor:
                continue
            if transition > candidate + int(self.args.trajectory_route_lookahead):
                break
            if float(gripper_route[transition] >= 0.5) != live_state:
                candidate = min(
                    candidate,
                    max(
                        0,
                        transition
                        - int(self.args.trajectory_route_lookahead)
                        - 1,
                    ),
                )
                break
        route.cursor = int(candidate)
        if route.cursor != previous_cursor:
            print(
                "[eiwam-rlbench] observation-progress route anchor "
                f"task={self.task_name} observed={observed:.3f} "
                f"latched={progress:.3f} cursor={previous_cursor}->{route.cursor}",
                flush=True,
            )

    @torch.inference_mode()
    def _maybe_recover_trajectory_route_from_visual_outcome(
        self,
        ee_pose: np.ndarray,
        images: dict[str, np.ndarray],
    ) -> bool:
        """Retry only after a route ends while the RGB-D outcome is incomplete."""
        estimator = self.trajectory_route_visual_outcome
        route = self.trajectory_route
        if (
            estimator is None
            or route is None
            or route.selected is None
            or self.task_name not in self.trajectory_route_visual_outcome_tasks
        ):
            return False
        at_terminal = route.cursor >= len(route.selected.ee_pose) - 1
        dwelled = route.terminal_dwell_count >= int(
            self.args.trajectory_route_visual_outcome_terminal_dwell
        )
        if not at_terminal or not dwelled:
            self.trajectory_route_visual_outcome_incomplete_count = 0
            return False
        if "front_points" not in images or "wrist_points" not in images:
            raise ValueError(
                "trajectory visual outcome requires front+wrist RGB-D points"
            )
        point_features = build_point_route_features(
            images["focus"],
            images["wrist"],
            images["front_points"],
            images["wrist_points"],
            ee_pose[:3],
            int(self.trajectory_route_visual_outcome_grid_size),
        )
        task_index = torch.tensor([self.task_index], device=self.device)
        zero_state = torch.zeros((1, 8), device=self.device)
        outcome_logit = estimator(
            torch.from_numpy(point_features).unsqueeze(0).to(self.device),
            zero_state,
            task_index,
        )
        outcome = float(torch.sigmoid(outcome_logit)[0].cpu())
        self.trajectory_route_visual_outcome_value = outcome
        if (
            route.terminal_dwell_count
            == int(self.args.trajectory_route_visual_outcome_terminal_dwell)
            or route.terminal_dwell_count % 25 == 0
        ):
            print(
                "[eiwam-rlbench] visual-outcome terminal diagnostic "
                f"task={self.task_name} seed={self.current_seed} "
                f"step={self.policy_step} dwell={route.terminal_dwell_count} "
                f"outcome={outcome:.6f}",
                flush=True,
            )
        capture_root = self.args.trajectory_route_terminal_feature_capture_dir
        capture_stride = int(
            self.args.trajectory_route_terminal_feature_capture_stride
        )
        if (
            capture_root is not None
            and (
                route.terminal_dwell_count
                == int(self.args.trajectory_route_visual_outcome_terminal_dwell)
                or route.terminal_dwell_count % capture_stride == 0
            )
        ):
            capture_task = Path(capture_root) / str(self.task_name)
            capture_task.mkdir(parents=True, exist_ok=True)
            capture_path = capture_task / (
                f"seed{self.current_seed}_route{route.alternate_index}_"
                f"dwell{route.terminal_dwell_count:04d}.npz"
            )
            np.savez_compressed(
                capture_path,
                point_features=np.asarray(point_features, dtype=np.float32),
                task_index=np.asarray(self.task_index, dtype=np.int64),
                seed=np.asarray(
                    -1 if self.current_seed is None else self.current_seed,
                    dtype=np.int64,
                ),
                route_index=np.asarray(route.alternate_index, dtype=np.int64),
                route_episode=np.asarray(route.selected.path.name),
                terminal_dwell=np.asarray(route.terminal_dwell_count, dtype=np.int64),
                phase517_outcome=np.asarray(outcome, dtype=np.float32),
            )
        if not self.args.trajectory_route_visual_outcome_recovery:
            return False
        outcome_threshold = self.trajectory_route_visual_outcome_thresholds.get(
            str(self.task_name),
            float(self.args.trajectory_route_visual_outcome_threshold),
        )
        if outcome < outcome_threshold:
            self.trajectory_route_visual_outcome_incomplete_count += 1
        else:
            self.trajectory_route_visual_outcome_incomplete_count = 0
        if self.trajectory_route_visual_outcome_incomplete_count < int(
            self.args.trajectory_route_visual_outcome_confirmations
        ):
            return False
        previous_episode = route.selected.path.name
        activation = "next_route"
        activated = route._activate_next_generic_route()
        if (
            not activated
            and self.args.trajectory_route_visual_outcome_replay_current_if_no_alternate
            and self.trajectory_route_visual_outcome_trigger_count
            < self.args.trajectory_route_visual_outcome_max_current_replays
        ):
            activated = route._restart_current_generic_route()
            activation = "replay_current"
        if not activated:
            return False
        self.trajectory_route_visual_outcome_trigger_count += 1
        self.trajectory_route_visual_outcome_incomplete_count = 0
        print(
            "[eiwam-rlbench] visual-outcome activated next train-only route "
            f"task={self.task_name} step={self.policy_step} "
            f"outcome={outcome:.3f} threshold={outcome_threshold:.3f} "
            f"activation={activation} previous_episode={previous_episode} "
            f"next_episode={route.selected.path.name}",
            flush=True,
        )
        return True

    def _apply_open_fridge_grasp_ridge(
        self, selected, images: dict[str, np.ndarray]
    ):
        predicted_grasp = self.open_fridge_grasp_ridge.predict(
            images["focus"], images["front_points"]
        )
        route_grasp = (
            selected.ee_pose[selected.alignment_index, :3]
            + selected.translation_offset
        )
        ridge_fusion = float(
            self.args.trajectory_route_open_fridge_grasp_ridge_fusion_override
            or self.open_fridge_grasp_ridge.fusion
        )
        correction = ridge_fusion * (predicted_grasp - route_grasp)
        correction[2] = 0.0
        correction_norm = float(np.linalg.norm(correction[:2]))
        apply_norm = float(
            self.args.trajectory_route_open_fridge_grasp_ridge_max_apply_norm
        )
        alignment_applied = not apply_norm or correction_norm <= apply_norm
        if not alignment_applied:
            correction[:] = 0.0
        correction_limit = float(
            self.args.trajectory_route_open_fridge_grasp_ridge_max_shift
        )
        if correction_norm > correction_limit:
            correction[:2] *= correction_limit / max(correction_norm, 1e-8)
        selected = replace(
            selected,
            translation_offset=(
                selected.translation_offset + correction
            ).astype(np.float32),
            final_translation_offset=(
                selected.final_translation_offset + correction
            ).astype(np.float32),
        )
        self.trajectory_route.selected = selected
        print(
            "[eiwam-rlbench] train-only OpenFridge object-frame alignment "
            f"predicted={predicted_grasp.tolist()} "
            f"fusion={ridge_fusion:.2f} "
            f"raw_xy_norm={correction_norm:.6f} "
            f"applied={alignment_applied} correction={correction.tolist()}",
            flush=True,
        )
        return selected

    def _trajectory_route_absolute(
        self,
        ee_pose: np.ndarray,
        gripper: float,
        images: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Execute one bounded step from a train-only retrieved trajectory."""
        if self.trajectory_route is None or self.task_name is None:
            raise RuntimeError("trajectory route is not configured")
        if self.trajectory_route.selected is None:
            selected = self.trajectory_route.select(
                self.task_name,
                images["focus"],
                images["wrist"],
                images.get("front_points"),
                images.get("wrist_points"),
            )
            task_toilet_grasp_ridge = self.toilet_grasp_ridges.get(self.task_name)
            if (
                task_toilet_grasp_ridge is not None
                and images.get("front_points") is not None
            ):
                predicted_grasp = task_toilet_grasp_ridge.predict(
                    images["focus"], images["front_points"]
                )
                route_grasp = (
                    selected.ee_pose[selected.alignment_index, :3]
                    + selected.translation_offset
                )
                correction = predicted_grasp - route_grasp
                correction[2] = 0.0
                correction_norm = float(np.linalg.norm(correction[:2]))
                correction_limit = float(
                    self.args.trajectory_route_toilet_grasp_ridge_max_shift
                )
                if correction_norm > correction_limit:
                    correction[:2] *= correction_limit / max(correction_norm, 1e-8)
                correction[:2] += task_toilet_grasp_ridge.position_bias_xy
                selected = replace(
                    selected,
                    translation_offset=(
                        selected.translation_offset + correction
                    ).astype(np.float32),
                    final_translation_offset=(
                        selected.final_translation_offset + correction
                    ).astype(np.float32),
                )
                orientation_prediction = task_toilet_grasp_ridge.predict_orientation(
                    images["focus"], images["front_points"]
                )
                if orientation_prediction is not None:
                    predicted_orientation, orientation_blend = orientation_prediction
                    route_orientation = selected.ee_pose[
                        selected.alignment_index, 3:7
                    ].astype(np.float32).copy()
                    route_orientation /= max(
                        float(np.linalg.norm(route_orientation)), 1e-8
                    )
                    if float(np.dot(predicted_orientation, route_orientation)) < 0.0:
                        predicted_orientation = -predicted_orientation
                    desired_orientation = (
                        (1.0 - orientation_blend) * route_orientation
                        + orientation_blend * predicted_orientation
                    )
                    desired_orientation /= max(
                        float(np.linalg.norm(desired_orientation)), 1e-8
                    )
                    route_inverse = route_orientation.copy()
                    route_inverse[:3] *= -1.0
                    orientation_offset = quaternion_multiply_xyzw(
                        desired_orientation, route_inverse
                    )
                    if selected.orientation_offset_xyzw is not None:
                        orientation_offset = quaternion_multiply_xyzw(
                            orientation_offset,
                            selected.orientation_offset_xyzw,
                        )
                    selected = replace(
                        selected,
                        orientation_offset_xyzw=orientation_offset.astype(np.float32),
                    )
                    print(
                        "[eiwam-rlbench] train-only toilet grasp orientation residual "
                        f"blend={orientation_blend:.3f} "
                        f"offset_xyzw={orientation_offset.tolist()}",
                        flush=True,
                    )
                self.trajectory_route.selected = selected
                print(
                    "[eiwam-rlbench] train-only toilet RGB-D grasp alignment "
                    f"predicted={predicted_grasp.tolist()} "
                    f"correction={correction.tolist()}",
                    flush=True,
                )
            if (
                self.task_name == "open_fridge"
                and self.open_fridge_grasp_ridge is not None
                and images.get("front_points") is not None
            ):
                minimum_distance = float(
                    self.args.trajectory_route_open_fridge_grasp_ridge_min_retrieval_distance
                )
                if selected.retrieval_distance < minimum_distance:
                    print(
                        "[eiwam-rlbench] train-only OpenFridge object-frame alignment "
                        f"skipped retrieval_distance={selected.retrieval_distance:.6f} "
                        f"minimum={minimum_distance:.6f}",
                        flush=True,
                    )
                else:
                    selected = self._apply_open_fridge_grasp_ridge(
                        selected, images
                    )
            print(
                "[eiwam-rlbench] selected train-only episodic route "
                f"task={self.task_name} episode={selected.path.name} "
                f"rgb_cos={selected.retrieval_distance:.6f} "
                f"grasp_offset={selected.translation_offset.tolist()} "
                f"target_offset={selected.final_translation_offset.tolist()}",
                flush=True,
            )
        self._maybe_recover_trajectory_route_from_visual_outcome(
            ee_pose, images
        )
        self._anchor_trajectory_route_from_observation(ee_pose, gripper, images)
        if self.trajectory_route.maybe_align_open_box_grasp(
            images["focus"],
            images.get("front_points"),
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered open-box alignment "
                f"task={self.task_name} policy_step={self.policy_step}",
                flush=True,
            )
        if self.trajectory_route.maybe_align_open_fridge_grasp(
            images["wrist"],
            images.get("wrist_points"),
            ee_pose,
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered open-fridge alignment "
                f"task={self.task_name} policy_step={self.policy_step}",
                flush=True,
            )
        if self.trajectory_route.maybe_align_open_microwave_grasp(
            images["wrist"],
            images.get("wrist_points"),
            ee_pose,
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered open-microwave alignment "
                f"task={self.task_name} policy_step={self.policy_step}",
                flush=True,
            )
        if self.trajectory_route.maybe_coarse_align_open_fridge_grasp(
            images["focus"],
            images.get("front_points"),
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered open-fridge coarse alignment "
                f"task={self.task_name} policy_step={self.policy_step}",
                flush=True,
            )
        if self.trajectory_route.maybe_recover_failed_plug_grasp(
            images["wrist"],
            images.get("wrist_points"),
            ee_pose,
            images["focus"],
            images.get("front_points"),
            current_gripper=gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered plug regrasp "
                f"task={self.task_name} policy_step={self.policy_step} "
                f"retry={self.trajectory_route.plug_retry_count}",
                flush=True,
            )
        if self.trajectory_route.maybe_recover_failed_umbrella_grasp(
            images["focus"],
            images.get("front_points"),
            ee_pose,
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered umbrella regrasp "
                f"task={self.task_name} policy_step={self.policy_step} "
                f"retry={self.trajectory_route.umbrella_retry_count}",
                flush=True,
            )
        if self.trajectory_route.maybe_align_slide_handle(
            images["wrist"],
            images.get("wrist_points"),
            ee_pose,
            gripper,
        ):
            print(
                "[eiwam-rlbench] observation-triggered slide alignment "
                f"task={self.task_name} policy_step={self.policy_step}",
                flush=True,
            )
        self.trajectory_route.observe_slide_outcome(
            images["wrist"], images.get("wrist_points"), ee_pose, gripper
        )
        self.trajectory_route.observe_open_microwave_outcome(
            images["wrist"], images.get("wrist_points"), ee_pose, gripper
        )
        self.trajectory_route.log_plug_terminal_rgbd_diagnostics(
            self.policy_step, ee_pose, gripper,
            images["wrist"], images.get("wrist_points"),
            images["focus"], images.get("front_points"),
        )
        self._maybe_apply_put_carry_endpoint(ee_pose, gripper, images)
        self._maybe_apply_put_carry_pose(ee_pose, gripper, images)
        target = None
        target_index = int(self.trajectory_route.cursor)
        if self.open_fridge_visual_tangent_steps_remaining > 0:
            target = self.trajectory_route.open_fridge_visual_tangent_target(
                ee_pose,
                images["wrist"],
                images.get("wrist_points"),
                self.args.trajectory_route_open_fridge_visual_tangent_step,
            )
            if target is None:
                print(
                    "[eiwam-rlbench] open-fridge visual tangent recovery stopped "
                    "because the live handle plane was not measurable",
                    flush=True,
                )
                self.open_fridge_visual_tangent_steps_remaining = 0
            else:
                self.open_fridge_visual_tangent_steps_remaining -= 1
        if target is None:
            target, target_index = self.trajectory_route.target(
                ee_pose,
                gripper,
                lookahead=self.args.trajectory_route_lookahead,
                search_back=self.args.trajectory_route_search_back,
                search_ahead=self.args.trajectory_route_search_ahead,
                orientation_weight_m_per_rad=(
                    self.args.trajectory_route_orientation_weight
                ),
                gripper_mismatch_m=self.args.trajectory_route_gripper_mismatch,
                wrist_rgb=images["wrist"],
                front_rgb=images["focus"],
                front_points=images.get("front_points"),
                wrist_points=images.get("wrist_points"),
            )
        put_action_proposal = self._put_dualview_action_proposal(
            target, target_index, gripper, images
        )
        put_relative_proposal = self._put_route_relative_residual_proposal(
            target, target_index, gripper, images
        )
        if put_action_proposal is not None or put_relative_proposal is not None:
            target = np.asarray(target, np.float32).copy()
            target[7] = 0.0
        target = self._apply_put_dualview_delta_release_gate(
            target, target_index, gripper, images
        )
        target = self._apply_plug_dualview_precontact_planner(
            target, target_index, gripper, images
        )
        target = self._apply_plug_dualview_candidate_planner(
            target, target_index, ee_pose, gripper, images
        )
        target = self._apply_plug_dualview_delta_release_gate(
            target, target_index, gripper, images
        )
        latent = self.action_adapter.absolute_action_to_latent(target, ee_pose)
        if put_action_proposal is not None:
            weight = float(self.args.trajectory_route_put_dualview_action_weight)
            latent = (
                (1.0 - weight) * latent + weight * put_action_proposal
            ).astype(np.float32)
        if put_relative_proposal is not None:
            weight = float(
                self.args.trajectory_route_put_relative_residual_weight
            )
            latent = (
                (1.0 - weight) * latent + weight * put_relative_proposal
            ).astype(np.float32)
        plug_action_proposal = self._plug_dualview_action_proposal(
            target, target_index, ee_pose, gripper, images
        )
        if plug_action_proposal is not None:
            weight = float(self.args.trajectory_route_plug_dualview_action_weight)
            latent = (
                (1.0 - weight) * latent + weight * plug_action_proposal
            ).astype(np.float32)
        open_fridge_action_proposal = self._open_fridge_dualview_action_proposal(
            target, target_index, gripper, images
        )
        if open_fridge_action_proposal is not None:
            weight = float(
                self.args.trajectory_route_open_fridge_dualview_action_weight
            )
            # OpenFridge failures settle into a near-zero route equilibrium.
            # A direction-only blend cannot leave that equilibrium, so the
            # bounded head contributes its demonstrated pull magnitude during
            # the short stall-triggered burst.
            latent[:6] = (
                (1.0 - weight) * latent[:6]
                + weight * open_fridge_action_proposal[:6]
            )
        route_nominal_latent = latent.copy()
        if self.task_name in self.trajectory_route_wam_residual_tasks:
            state = self.normalizer.normalize_states(
                np.stack(
                    self._strided_context(self.states, self.initial_state)
                ).astype(np.float32)
            )
            batch = {
                "context_rgb": self._tensor_images(self.front, self.initial_front),
                "context_wrist": self._tensor_images(self.wrist, self.initial_wrist),
                "robot_state": torch.from_numpy(state).unsqueeze(0).to(self.device),
                "task_index": torch.tensor([self.task_index], device=self.device),
            }
            if self.spatial_grid_size > 0:
                batch["context_spatial"] = self._tensor_spatial()
            if self.highres_query_grid_size > 0:
                batch["context_highres_spatial"] = self._tensor_spatial(
                    self.highres_query_grid_size
                )
            wam_prediction = self.model.sample_rlbench_actions(
                batch,
                steps=self.args.flow_steps,
                anchor_weight=self.args.anchor_weight,
            )[0].float().cpu().numpy()
            wam_prediction = self.normalizer.denormalize_actions(wam_prediction)
            wam_latent = wam_prediction[0]
            weight = float(self.args.trajectory_route_wam_residual_weight)
            # Blend directions, never raw displacements.  Raw convex mixing can
            # create a non-zero equilibrium where the WAM delta cancels the
            # route attraction before the arm reaches its target.  Preserving
            # the route magnitude makes the learned correction vanish with the
            # route error and therefore keeps target convergence intact.
            for start, end in ((0, 3), (3, 6)):
                route_norm = float(np.linalg.norm(latent[start:end]))
                wam_norm = float(np.linalg.norm(wam_latent[start:end]))
                if route_norm <= 1e-8 or wam_norm <= 1e-8:
                    continue
                direction = (
                    (1.0 - weight) * latent[start:end] / route_norm
                    + weight * wam_latent[start:end] / wam_norm
                )
                direction_norm = float(np.linalg.norm(direction))
                if direction_norm > 1e-8:
                    latent[start:end] = route_norm * direction / direction_norm
        recovery_gripper_override = None
        if (
            self.learned_contact_recovery is not None
            and self.task_name in self.learned_contact_recovery_tasks
            and self.trajectory_route.selected is not None
        ):
            selected_route = self.trajectory_route.selected
            reference_index = min(
                max(int(self.trajectory_route.cursor), 0),
                len(selected_route.ee_pose) - 1,
            )
            if self.args.learned_contact_recovery_observed_progress_reference:
                observed_reference = self.trajectory_route_observation_progress_value
                if observed_reference is not None:
                    reference_index = int(
                        round(
                            float(observed_reference)
                            * max(len(selected_route.ee_pose) - 1, 0)
                        )
                    )
            reference_pose = selected_route.ee_pose[reference_index].copy()
            reference_pose[:3] += self.trajectory_route._offset_for_index(
                reference_index
            )
            route_deviation_m = float(
                np.linalg.norm(ee_pose[:3] - reference_pose[:3])
            )
            route_progress = float(reference_index) / max(
                float(len(selected_route.ee_pose) - 1), 1.0
            )
            state = self.normalizer.normalize_states(
                np.stack(
                    self._strided_context(self.states, self.initial_state)
                ).astype(np.float32)
            )
            recovery_batch = {
                "context_rgb": self._tensor_images(
                    self.front, self.initial_front
                ),
                "context_wrist": self._tensor_images(
                    self.wrist, self.initial_wrist
                ),
                "robot_state": torch.from_numpy(state).unsqueeze(0).to(
                    self.device
                ),
                "task_index": torch.tensor(
                    [self.task_index], device=self.device
                ),
            }
            if self.spatial_grid_size > 0:
                recovery_batch["context_spatial"] = self._tensor_spatial()
            if self.highres_query_grid_size > 0:
                recovery_batch["context_highres_spatial"] = self._tensor_spatial(
                    self.highres_query_grid_size
                )
            recovery_context = self.model.encode_rlbench_context(recovery_batch)
            recovery_features = learned_contact_recovery_features(
                route_progress,
                route_nominal_latent,
                gripper,
                float(target[7]),
                route_deviation_m,
            )
            recovery_output = self.learned_contact_recovery(
                recovery_context,
                torch.from_numpy(route_nominal_latent).unsqueeze(0).to(
                    self.device
                ),
                torch.from_numpy(recovery_features).unsqueeze(0).to(
                    self.device
                ),
                recovery_batch["task_index"],
            )
            recovery_probability = float(
                torch.sigmoid(recovery_output["recovery_logit"])[0].cpu()
            )
            recovery_support_active = bool(
                route_progress
                >= float(self.args.learned_contact_recovery_min_progress)
                and route_progress
                <= float(self.args.learned_contact_recovery_max_progress)
                and max(
                    int(self.trajectory_route_observation_progress_stall_count),
                    int(
                        self.trajectory_route_observation_progress_cursor_stall_count
                    ),
                )
                >= int(self.args.learned_contact_recovery_min_stall_count)
            )
            recovery_triggered = bool(
                recovery_support_active
                and (
                    int(self.args.learned_contact_recovery_max_triggers) <= 0
                    or self.learned_contact_recovery_trigger_count
                    < int(self.args.learned_contact_recovery_max_triggers)
                )
                and route_deviation_m
                >= float(self.args.learned_contact_recovery_min_deviation_m)
                and recovery_probability
                >= float(self.args.learned_contact_recovery_threshold)
            )
            recovery_residual = None
            recovery_direct_action = None
            recovery_decay = 1.0
            if recovery_support_active and self.learned_contact_recovery_action_queue:
                recovery_direct_action = (
                    self.learned_contact_recovery_action_queue.popleft()
                )
            elif recovery_triggered:
                self.learned_contact_recovery_trigger_count += 1
                recovery_residual = (
                    recovery_output["continuous_residual"][0]
                    .float()
                    .cpu()
                    .numpy()
                )
                self.learned_contact_recovery_cached_residual = recovery_residual.copy()
                recovery_sequence = (
                    recovery_output["recovery_action_sequence"][0]
                    .float()
                    .cpu()
                    .numpy()
                )
                if bool(recovery_output.get("sequence_gripper", False)):
                    recovery_gripper_sequence = (
                        recovery_output["gripper_logits_sequence"][0]
                        .float()
                        .cpu()
                        .numpy()
                        >= 0.0
                    ).astype(np.float32)
                    recovery_sequence = np.concatenate(
                        (recovery_sequence, recovery_gripper_sequence[:, None]),
                        axis=-1,
                    )
                    if self.args.learned_contact_recovery_geometric_regrasp:
                        if len(recovery_sequence) != 8:
                            raise ValueError(
                                "geometric regrasp requires an eight-action checkpoint"
                            )
                        current_pose = np.asarray(ee_pose[:7], dtype=np.float32)
                        target_pose = np.asarray(reference_pose[:7], dtype=np.float32)

                        def interpolate_pose(alpha: float) -> np.ndarray:
                            pose = (
                                (1.0 - alpha) * current_pose
                                + alpha * target_pose
                            ).astype(np.float32)
                            left_q = current_pose[3:7]
                            right_q = target_pose[3:7].copy()
                            if float(np.dot(left_q, right_q)) < 0.0:
                                right_q *= -1.0
                            pose[3:7] = (1.0 - alpha) * left_q + alpha * right_q
                            pose[3:7] /= max(
                                float(np.linalg.norm(pose[3:7])), 1e-8
                            )
                            return pose

                        recovery_poses = [
                            current_pose,
                            interpolate_pose(1.0 / 3.0),
                            interpolate_pose(2.0 / 3.0),
                            target_pose,
                            target_pose,
                        ]
                        for offset in range(1, 4):
                            index = min(
                                reference_index + offset,
                                len(selected_route.ee_pose) - 1,
                            )
                            pose = selected_route.ee_pose[index].copy()
                            pose[:3] += self.trajectory_route._offset_for_index(index)
                            recovery_poses.append(pose.astype(np.float32))
                        geometric_sequence = []
                        previous_pose = current_pose
                        for pose, recovery_gripper in zip(
                            recovery_poses, recovery_gripper_sequence
                        ):
                            absolute = np.concatenate(
                                (pose, [float(recovery_gripper)])
                            ).astype(np.float32)
                            geometric_sequence.append(
                                self.action_adapter.absolute_action_to_latent(
                                    absolute, previous_pose
                                )
                            )
                            previous_pose = pose
                        recovery_sequence = np.asarray(
                            geometric_sequence, dtype=np.float32
                        )
                        # Resume the demonstrated suffix from the same visually
                        # inferred phase after the queued close-and-pull sequence.
                        # Without this reset the pre-recovery cursor may remain far
                        # ahead and immediately pull the arm away from the handle.
                        self.trajectory_route.cursor = min(
                            reference_index + 4,
                            len(selected_route.ee_pose) - 1,
                        )
                        print(
                            "[eiwam-rlbench] learned geometric regrasp decoded "
                            f"distance_m={float(np.linalg.norm(target_pose[:3] - current_pose[:3])):.4f} "
                            f"gripper={recovery_gripper_sequence.astype(int).tolist()}",
                            flush=True,
                        )
                for start, end, maximum in (
                    (0, 3, float(self.args.learned_contact_recovery_max_step)),
                    (3, 6, float(self.args.learned_contact_recovery_max_rotation)),
                ):
                    if maximum <= 0.0:
                        continue
                    norms = np.linalg.norm(recovery_sequence[:, start:end], axis=1)
                    oversized = norms > maximum
                    if np.any(oversized):
                        recovery_sequence[oversized, start:end] *= (
                            maximum / np.maximum(norms[oversized], 1e-8)
                        )[:, None]
                recovery_direct_action = recovery_sequence[0]
                self.learned_contact_recovery_action_queue.extend(
                    action.copy() for action in recovery_sequence[1:]
                )
                self.learned_contact_recovery_hysteresis_remaining = int(
                    self.args.learned_contact_recovery_hysteresis_steps
                )
            elif (
                recovery_support_active
                and self.learned_contact_recovery_hysteresis_remaining > 0
            ):
                total_steps = int(self.args.learned_contact_recovery_hysteresis_steps)
                age = total_steps - self.learned_contact_recovery_hysteresis_remaining + 1
                recovery_decay = float(
                    self.args.learned_contact_recovery_hysteresis_decay
                ) ** age
                recovery_residual = (
                    self.learned_contact_recovery_cached_residual * recovery_decay
                )
                self.learned_contact_recovery_hysteresis_remaining -= 1
            else:
                self.learned_contact_recovery_hysteresis_remaining = 0
                self.learned_contact_recovery_action_queue.clear()

            recovery_active = (
                recovery_residual is not None or recovery_direct_action is not None
            )
            if recovery_active:
                corrected = (
                    recovery_direct_action
                    if recovery_direct_action is not None
                    else route_nominal_latent[:6] + recovery_residual
                )
                if np.asarray(corrected).shape[-1] == 7:
                    recovery_gripper_override = float(corrected[6])
                weight = float(self.args.learned_contact_recovery_weight)
                latent[:6] = (
                    (1.0 - weight) * latent[:6]
                    + weight * np.asarray(corrected)[:6]
                )
                if not self.learned_contact_recovery_was_active:
                    print(
                        "[eiwam-rlbench] learned contact recovery triggered "
                        f"task={self.task_name} step={self.policy_step} "
                        f"probability={recovery_probability:.3f} "
                        f"route_progress={route_progress:.3f} "
                        f"reference_index={reference_index} "
                        f"route_deviation_m={route_deviation_m:.4f} "
                        "stall_count="
                        f"{max(self.trajectory_route_observation_progress_stall_count, self.trajectory_route_observation_progress_cursor_stall_count)} "
                        f"hysteresis_decay={recovery_decay:.3f}",
                        flush=True,
                    )
            self.learned_contact_recovery_was_active = recovery_active
        translation_norm = float(np.linalg.norm(latent[:3]))
        translation_max_step = self.args.trajectory_route_max_step
        if (
            self.task_name == "slide_cabinet_open"
            and self.args.trajectory_route_slide_pull_max_step > 0.0
            and gripper < 0.5
            and self.trajectory_route.selected is not None
            and self.trajectory_route._slide_pull_position_only_active(
                self.trajectory_route.selected.path
            )
        ):
            translation_max_step = self.args.trajectory_route_slide_pull_max_step
        if (
            self.task_name == "plug_charger_in_power_supply"
            and self.args.trajectory_route_plug_contact_max_step > 0.0
            and self.trajectory_route.selected is not None
            and self.trajectory_route._plug_contact_margin_active(
                self.trajectory_route.selected.path
            )
        ):
            translation_max_step = self.args.trajectory_route_plug_contact_max_step
        if translation_norm > translation_max_step:
            latent[:3] *= translation_max_step / translation_norm
        rotation_norm = float(np.linalg.norm(latent[3:6]))
        if rotation_norm > self.args.trajectory_route_max_rotation:
            latent[3:6] *= self.args.trajectory_route_max_rotation / rotation_norm
        latent[6] = (
            float(target[7])
            if recovery_gripper_override is None
            else recovery_gripper_override
        )
        latent, recovered = recover_finite_latent_action(latent, gripper)
        absolute = self.action_adapter.latent_action_to_absolute(latent, ee_pose)
        workspace = self.safety.get("task_workspace", {}).get(
            self.task_name, self.safety.get("global_workspace")
        )
        if workspace:
            absolute[:3] = np.clip(
                absolute[:3],
                np.asarray(workspace["lower_xyz"], dtype=np.float32),
                np.asarray(workspace["upper_xyz"], dtype=np.float32),
            )
        if recovered or not np.all(np.isfinite(absolute)):
            safe_pose = self.trajectory_route._safe_plug_search_pose(
                ee_pose,
                ee_pose,
                np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
            )
            if safe_pose is None:
                raise RuntimeError("trajectory route has no finite action fallback")
            safe_gripper = float(gripper) if np.isfinite(float(gripper)) else 1.0
            absolute = np.concatenate([safe_pose, [safe_gripper]]).astype(np.float32)
        selected = self.trajectory_route.selected
        if selected is not None:
            release = np.flatnonzero(
                (selected.gripper[:-1] < 0.5)
                & (selected.gripper[1:] >= 0.5)
            )
            event_indices = [selected.alignment_index]
            if release.size:
                event_indices.append(int(release[0] + 1))
            if any(abs(target_index - event) <= 2 for event in event_indices):
                print(
                    "[eiwam-rlbench] trajectory contact event "
                    f"task={self.task_name} policy_step={self.policy_step} "
                    f"target_index={target_index} ee={ee_pose[:3].tolist()} "
                    f"target={target[:3].tolist()} action={absolute[:3].tolist()} "
                    f"gripper_now={float(gripper):.1f} "
                    f"gripper_target={float(target[7]):.1f}",
                    flush=True,
                )
        if self.policy_step == 1 or self.policy_step % 25 == 0:
            print(
                "[eiwam-rlbench] train-only episodic route step "
                f"task={self.task_name} policy_step={self.policy_step} "
                f"target_index={target_index}",
                flush=True,
            )
        arm_translation = float(np.linalg.norm(absolute[:3] - ee_pose[:3]))
        arm_rotation = float(
            quaternion_angle_xyzw(absolute[3:7][None], ee_pose[3:7])[0]
        )
        # A tiny non-zero Cartesian fallback is needed only for OpenFridge,
        # where CoppeliaSim can reject an exactly stationary planned path.
        # Other tasks intentionally dwell at contact/terminal poses; nudging
        # those holds (notably PlugCharger seating) changes their semantics.
        if (
            self.task_name == "open_fridge"
            and arm_translation < 0.00075
            and arm_rotation < 0.005
        ):
            direction = np.asarray(
                [0.0, 0.0, 1.0 if self.policy_step % 2 else -1.0],
                dtype=np.float32,
            )
            safe_pose = self.trajectory_route._safe_plug_search_pose(
                absolute[:7], ee_pose, direction
            )
            if safe_pose is None:
                raise RuntimeError("trajectory route has no non-zero arm action")
            absolute = np.concatenate([safe_pose, [absolute[7]]]).astype(np.float32)
            print(
                "[eiwam-rlbench] trajectory route replaced near-zero arm path "
                f"step={self.policy_step}",
                flush=True,
            )
        self.action_adapter.assert_action_contract(absolute)
        return absolute.astype(np.float32)

    @torch.inference_mode()
    def act(self, message: dict, images: dict[str, np.ndarray]) -> dict:
        ee_pose, pose_recovered = recover_finite_ee_pose(
            message.get("ee_pose", []), self.last_valid_ee_pose
        )
        plug_search_recovery = (
            self.task_name == "plug_charger_in_power_supply"
            and bool(
                getattr(
                    self.args, "trajectory_route_plug_insertion_search", False
                )
            )
        )
        if pose_recovered:
            self.invalid_ee_pose_streak += 1
            if self.invalid_ee_pose_streak > 3 and not plug_search_recovery:
                raise ValueError("RLBench emitted consecutive non-finite EE poses")
            print(
                f"[eiwam-rlbench] recovered non-finite EE pose "
                f"task={self.task_name} step={self.policy_step + 1} "
                f"streak={self.invalid_ee_pose_streak}",
                flush=True,
            )
        else:
            self.invalid_ee_pose_streak = 0
        self.last_valid_ee_pose = ee_pose.copy()
        clean_message = dict(message)
        clean_message["ee_pose"] = ee_pose.tolist()
        self._append_context(clean_message, images)
        self.ee_history.append(ee_pose[:3].copy())
        self.policy_step += 1
        keypose_config = self._keypose_route_config()
        hybrid_keypose_route = (
            self.task_name in self.trajectory_route_tasks
            and self.point_route_episode_active
        )
        if hybrid_keypose_route:
            if self.keypose_route_cooldown_remaining > 0:
                self.keypose_route_cooldown_remaining -= 1
            if (
                self.keypose_route_remaining == 0
                and self.keypose_route_cooldown_remaining == 0
                and (
                    int(keypose_config["max_triggers"]) == 0
                    or self.keypose_route_trigger_count
                    < int(keypose_config["max_triggers"])
                )
                and self.policy_step >= int(keypose_config["min_step"])
                and detect_ee_stagnation(
                    self.ee_history,
                    int(keypose_config["window"]),
                    float(keypose_config["threshold"]),
                )
            ):
                self.keypose_route_remaining = int(keypose_config["horizon"])
                self.keypose_route_trigger_count += 1
                self.chunk = None
                self.chunk_index = 0
                print(
                    "[eiwam-rlbench] train-only trajectory/keypose hybrid triggered "
                    f"task={self.task_name} step={self.policy_step} "
                    f"horizon={self.keypose_route_remaining} "
                    f"trigger={self.keypose_route_trigger_count}/"
                    f"{int(keypose_config['max_triggers']) or 'unlimited'}",
                    flush=True,
                )
        if (
            self.task_name in self.trajectory_route_tasks
            and self.keypose_route_remaining == 0
        ):
            gripper = float(message.get("gripper", 1.0))
            if not np.isfinite(gripper):
                gripper = 1.0
            if pose_recovered:
                # Do not feed a simulator-corrupted pose through quaternion
                # delta conversion, and never issue a zero-length arm path.
                # This applies to every trajectory-routed task: PyRep can emit
                # one bad EE frame after a contact-heavy planned motion.
                direction = np.asarray(
                    [0.0, 0.0, 1.0 if self.invalid_ee_pose_streak % 2 else -1.0],
                    dtype=np.float32,
                )
                safe_pose = self.trajectory_route._safe_plug_search_pose(
                    ee_pose, ee_pose, direction
                )
                if safe_pose is None:
                    raise RuntimeError("plug search has no finite EE recovery action")
                absolute = np.concatenate([safe_pose, [gripper]]).astype(np.float32)
                self.action_adapter.assert_action_contract(absolute)
                print(
                    "[eiwam-rlbench] trajectory route emitted finite non-zero "
                    f"recovery action step={self.policy_step}",
                    flush=True,
                )
                return {"action": absolute.astype(float).tolist()}
            absolute = self._trajectory_route_absolute(
                ee_pose, gripper, images
            )
            return {"action": absolute.astype(float).tolist()}
        if self.contact_recovery_cooldown_remaining > 0:
            self.contact_recovery_cooldown_remaining -= 1
        if self.visual_recovery_cooldown_remaining > 0:
            self.visual_recovery_cooldown_remaining -= 1
        if self.correction_gate_cooldown_remaining > 0:
            self.correction_gate_cooldown_remaining -= 1
        if self.keypose_route_cooldown_remaining > 0 and not hybrid_keypose_route:
            self.keypose_route_cooldown_remaining -= 1
        if (
            self.point_route_episode_active
            and self.keypose_route_remaining == 0
            and self.keypose_route_cooldown_remaining == 0
            and (
                int(keypose_config["max_triggers"]) == 0
                or self.keypose_route_trigger_count
                < int(keypose_config["max_triggers"])
            )
            and self.policy_step >= int(keypose_config["min_step"])
            and detect_ee_stagnation(
                self.ee_history,
                int(keypose_config["window"]),
                float(keypose_config["threshold"]),
            )
        ):
            self.keypose_route_remaining = int(keypose_config["horizon"])
            self.keypose_route_trigger_count += 1
            self.chunk = None
            self.chunk_index = 0
            print(
                "[eiwam-rlbench] train-only macro-keypose route triggered "
                f"task={self.task_name} step={self.policy_step} "
                f"horizon={self.keypose_route_remaining} "
                f"trigger={self.keypose_route_trigger_count}/"
                f"{int(keypose_config['max_triggers']) or 'unlimited'}",
                flush=True,
            )
        if should_trigger_correction_gate(
            self.task_name or "",
            self.correction_gate_tasks,
            self.ee_history,
            self.policy_step,
            self.args.correction_gate_window,
            self.args.correction_gate_threshold,
            self.args.correction_gate_min_step,
            self.correction_gate_remaining,
            self.correction_gate_cooldown_remaining,
            self.args.correction_gate_after_contact_recovery,
            self.contact_recovery_trigger_count,
            self.contact_recovery_remaining,
        ):
            self.correction_gate_remaining = self.args.correction_gate_horizon
            self.chunk = None
            self.chunk_index = 0
            print(
                "[eiwam-rlbench] train-only learned correction gate triggered "
                f"task={self.task_name} step={self.policy_step} "
                f"horizon={self.correction_gate_remaining}",
                flush=True,
            )
        if (
            self.task_name == "reach_target"
            and self.grounded_target_xyz is None
        ):
            if "front_points" in images:
                self.grounded_target_xyz = red_reach_target_centroid(
                    np.asarray(images["focus"], dtype=np.uint8),
                    np.asarray(images["front_points"], dtype=np.float32),
                )
            elif self.reach_target_calibration is not None:
                self.grounded_target_xyz = predict_reach_target_xyz(
                    np.asarray(images["focus"], dtype=np.uint8),
                    self.reach_target_calibration,
                )
            if self.grounded_target_xyz is None:
                raise ValueError("red reach target is not visible in ordinary observations")
            print(
                "[eiwam-rlbench] observation-grounded reach target "
                f"{self.grounded_target_xyz.tolist()}",
                flush=True,
            )
        chunk_limit = (
            len(self.chunk)
            if self.chunk is not None and self.keypose_chunk_active
            else min(
                len(self.chunk) if self.chunk is not None else 1,
                max(1, self.args.chunk_exec_steps),
            )
        )
        if self.chunk is None or self.chunk_index >= chunk_limit:
            state = self.normalizer.normalize_states(
                np.stack(self._strided_context(self.states, self.initial_state)).astype(np.float32)
            )
            batch = {
                "context_rgb": self._tensor_images(self.front, self.initial_front),
                "context_wrist": self._tensor_images(self.wrist, self.initial_wrist),
                "robot_state": torch.from_numpy(state).unsqueeze(0).to(self.device),
                "task_index": torch.tensor([self.task_index], device=self.device),
            }
            if self.spatial_grid_size > 0:
                batch["context_spatial"] = self._tensor_spatial()
            if self.highres_query_grid_size > 0:
                batch["context_highres_spatial"] = self._tensor_spatial(
                    self.highres_query_grid_size
                )
            task_action_scale = (
                1.0
                if self.task_name not in self.correction_gate_tasks
                else (
                    self.args.correction_gate_scale
                    if self.correction_gate_remaining > 0
                    else 0.0
                )
            )
            if self.keypose_route_remaining > 0:
                if self.keypose_route_kind == "point":
                    if "front_points" not in images or "wrist_points" not in images:
                        raise ValueError(
                            "PointRoute requires standard front+wrist point-cloud observations"
                        )
                    raw_state = np.concatenate((
                        ee_pose[:7], [float(message.get("gripper", 1.0))],
                    )).astype(np.float32)
                    point_features = build_point_route_features(
                        images["focus"], images["wrist"],
                        images["front_points"], images["wrist_points"],
                        ee_pose[:3], self.point_route_grid_size,
                    )
                    if self.point_route_state_dim == 9:
                        if self.keypose_observation_progress is None:
                            reference = self.point_route_task_reference_steps[self.task_name]
                            progress = min(1.0, float(self.policy_step - 1) / reference)
                        else:
                            progress_logit = self.keypose_observation_progress(
                                torch.from_numpy(point_features).unsqueeze(0).to(self.device),
                                torch.from_numpy(raw_state).unsqueeze(0).to(self.device),
                                batch["task_index"],
                            )
                            observed = float(torch.sigmoid(progress_logit)[0].cpu())
                            progress = advance_observation_progress(
                                self.keypose_observation_progress_value,
                                observed,
                                float(keypose_config["progress_max_advance"]),
                            )
                            self.keypose_observation_progress_value = progress
                        raw_state = np.concatenate((raw_state, [progress])).astype(np.float32)
                    route_points = torch.from_numpy(point_features).unsqueeze(0).to(self.device)
                    route_state = torch.from_numpy(raw_state).unsqueeze(0).to(self.device)
                    diagnose_point = (
                        self.args.point_route_diagnostic_interval > 0
                        and self.policy_step % self.args.point_route_diagnostic_interval == 0
                    )
                    world_context = (
                        self.model.encode_rlbench_context(batch).float()
                        if self.keypose_route.world_context_dim else None
                    )
                    world_route_logits = None
                    if (world_context is not None
                            and self.point_route_world_context_kind == "anchor_dynamics_mean"):
                        world_prediction = self.model.predict_rlbench_world(
                            world_context,
                            self.model._anchor_latent(
                                world_context, batch["task_index"],
                                task_action_scale=1.0,
                            ),
                        )
                        world_route_logits = world_prediction["route_logits"]
                        world_context = world_context + world_prediction["future_latent"].mean(dim=1)
                    if diagnose_point:
                        output_tensor, point_landmarks, point_attention = self.keypose_route(
                            route_points, route_state, batch["task_index"],
                            return_landmarks=True,
                            world_context=world_context,
                            world_context_scale=self.args.point_route_world_scale,
                        )
                    else:
                        output_tensor = self.keypose_route(
                            route_points, route_state, batch["task_index"],
                            world_context=world_context,
                            world_context_scale=self.args.point_route_world_scale,
                        )
                elif self.keypose_route_kind == "spatial":
                    output_tensor = self.keypose_route(
                        batch["context_spatial"], batch["robot_state"],
                        batch["task_index"],
                    )
                else:
                    context = self.model.encode_rlbench_context(batch)
                    output_tensor = self.keypose_route(context, batch["task_index"])
                output = output_tensor[0].float().cpu().numpy()
                macro_action = np.zeros(7, dtype=np.float32)
                macro_action[:6] = (
                    output[:6] * self.keypose_target_std[self.task_index]
                    + self.keypose_target_mean[self.task_index]
                )
                # Action amplitude and outlier clipping are distinct controls.
                # Earlier experiments changed only the q99.5 clipping envelope,
                # which leaves ordinary predictions untouched.  This factor
                # attenuates every predicted macro displacement before it is
                # divided into safe incremental commands.
                macro_action[:6] *= float(keypose_config["action_scale"])
                limit = (
                    self.keypose_target_abs_q995[self.task_index]
                    * float(keypose_config["limit_scale"])
                )
                macro_action[:6] = np.clip(macro_action[:6], -limit, limit)
                if self.keypose_route_kind == "point":
                    self.point_route_latest_contact_distance_m = (
                        float(np.linalg.norm(macro_action[:3]))
                        / float(keypose_config["action_scale"])
                    )
                if self.keypose_route_kind == "point" and diagnose_point:
                    attention_row = point_attention[0, 0].float().cpu().numpy()
                    top = int(np.argmax(attention_row))
                    top_point = point_features[top]
                    landmark = point_landmarks[0, 0].float().cpu().numpy()
                    if self.args.point_route_diagnostic_dir is not None:
                        directory = self.args.point_route_diagnostic_dir
                        directory.mkdir(parents=True, exist_ok=True)
                        path = directory / (
                            f"{self.task_name}_seed{self.current_seed}_step"
                            f"{self.policy_step:04d}.npz"
                        )
                        np.savez_compressed(
                            path,
                            front_rgb=np.asarray(images["focus"], dtype=np.uint8),
                            wrist_rgb=np.asarray(images["wrist"], dtype=np.uint8),
                            point_features=point_features,
                            attention=point_attention[0].float().cpu().numpy(),
                            landmarks=point_landmarks[0].float().cpu().numpy(),
                            state=raw_state,
                            model_output=output,
                            world_route_logits=(
                                world_route_logits[0].float().cpu().numpy()
                                if world_route_logits is not None else np.empty((0,), np.float32)
                            ),
                            task=self.task_name,
                            seed=self.current_seed,
                            step=self.policy_step,
                        )
                    print("[eiwam-rlbench] point-route diagnostic "
                          f"step={self.policy_step} task={self.task_name} "
                          f"ee_xyz={np.round(ee_pose[:3], 4).tolist()} "
                          f"goal_delta={np.round(macro_action[:3] / float(keypose_config['action_scale']), 4).tolist()} "
                          f"landmark_xyz={np.round(ee_pose[:3] + 0.5 * landmark, 4).tolist()} "
                          f"top_point_xyz={np.round(ee_pose[:3] + 0.5 * top_point[:3], 4).tolist()} "
                          f"top_point_rgb={np.round((top_point[3:6] + 1) * 127.5).astype(int).tolist()} "
                          f"top_attention={attention_row[top]:.4f} "
                          f"gripper_logit={output[6]:.3f}", flush=True)
                if self.keypose_gripper_steps == 1:
                    macro_action[6] = float(
                        1.0 / (1.0 + np.exp(-np.clip(output[6], -30.0, 30.0))) >= 0.5
                    )
                else:
                    macro_action[6] = float(message.get("gripper", 1.0))
                prediction = split_macro_action(macro_action, self.keypose_route_remaining)
                if self.keypose_gripper_steps > 1:
                    prediction[:, 6] = resample_binary_gripper_sequence(
                        output[6 : 6 + self.keypose_gripper_steps],
                        self.keypose_route_remaining,
                    )
                self.keypose_chunk_active = True
            else:
                prediction = self.model.sample_rlbench_actions(
                    batch,
                    steps=self.args.flow_steps,
                    anchor_weight=self.args.anchor_weight,
                    task_action_scale=task_action_scale,
                )[0].float().cpu().numpy()
                prediction = self.normalizer.denormalize_actions(prediction)
                if (self.waypoint_action_mixer is not None
                        and self.task_name in self.waypoint_action_mixer_tasks):
                    with torch.inference_mode():
                        context = self.model.encode_rlbench_context(batch).float()
                        waypoint_step = self.waypoint_action_probe(context) * (0.1 / 16.0)
                        base_xyz = torch.as_tensor(
                            prediction[0, :3], device=self.device,
                            dtype=context.dtype,
                        ).unsqueeze(0)
                        mixing_input = torch.cat((context, base_xyz, waypoint_step), dim=-1)
                        alpha = torch.sigmoid(self.waypoint_action_mixer(mixing_input))
                        blended = base_xyz + alpha * (waypoint_step - base_xyz)
                        prediction[0, :3] = blended[0].cpu().numpy()
                if (self.contact_goal_adapter is not None
                        and self.task_name in self.contact_goal_tasks
                        and float(message.get("gripper", 1.0)) >= 0.5):
                    goal = torch.as_tensor(
                        self._initial_contact_goal_xyz(), device=self.device,
                        dtype=torch.float32).unsqueeze(0)
                    current = torch.as_tensor(
                        np.concatenate((ee_pose[:7], [float(message.get("gripper", 1.0))])),
                        device=self.device, dtype=torch.float32).unsqueeze(0)
                    base = torch.as_tensor(prediction[0].copy(), device=self.device,
                                           dtype=torch.float32).unsqueeze(0)
                    feature = adapter_features(goal, current, base)
                    contact_output = self.contact_goal_adapter(feature, base)
                    contact_xyz, contact_grip = contact_output[:2]
                    prediction[0, :3] = contact_xyz[0].cpu().numpy()
                    if self.contact_goal_learn_rotation:
                        prediction[0, 3:6] = contact_output[2][0].cpu().numpy()
                    prediction[0, 6] = float(contact_grip[0].cpu())
                prediction[:, 6] = (
                    1.0 / (1.0 + np.exp(-np.clip(prediction[:, 6], -30.0, 30.0))) >= 0.5
                ).astype(np.float32)
                self.keypose_chunk_active = False
            self.chunk = prediction
            self.chunk_index = 0
        latent = self.chunk[self.chunk_index].copy()
        self.chunk_index += 1
        if (self.wrist_contact_gate is not None
                and self.task_name in self.contact_goal_tasks
                and float(message.get("gripper", 1.0)) >= 0.5):
            ready_probability = self._wrist_contact_ready_probability(ee_pose)
            latent[6] = float(ready_probability < self.wrist_contact_gate_threshold)
            if self.policy_step % 50 == 0:
                print("[eiwam-rlbench] learned wrist contact diagnostic "
                      f"task={self.task_name} step={self.policy_step} "
                      f"probability={ready_probability:.4f} "
                      f"goal_distance_m={np.linalg.norm(self.wrist_contact_goal_xyz - ee_pose[:3]):.4f}",
                      flush=True)
            if ready_probability >= self.wrist_contact_gate_threshold:
                print("[eiwam-rlbench] learned wrist contact ready "
                      f"task={self.task_name} step={self.policy_step} "
                      f"probability={ready_probability:.4f}", flush=True)
        is_keypose_action = bool(self.keypose_chunk_active)
        if is_keypose_action:
            self.keypose_route_remaining -= 1
            if self.keypose_route_remaining == 0:
                self.chunk = None
                self.chunk_index = 0
                self.keypose_chunk_active = False
                self.keypose_route_cooldown_remaining = int(
                    keypose_config["cooldown"]
                )
        if self.task_name in self.correction_gate_tasks and self.correction_gate_remaining > 0:
            self.correction_gate_remaining -= 1
            if self.correction_gate_remaining == 0:
                self.correction_gate_cooldown_remaining = self.args.correction_gate_cooldown
                self.chunk = None
                self.chunk_index = 0
        latent[6], self.gripper_latched_closed = update_gripper_latch(
            self.task_name,
            float(latent[6]),
            self.gripper_latch_tasks,
            self.gripper_latched_closed,
        )
        if is_keypose_action and self.keypose_route_kind == "point":
            if self.point_route_latched_closed:
                latent[6] = 0.0
            elif (self.args.point_route_close_distance_m > 0
                  and float(message.get("gripper", 1.0)) >= 0.5
                  and latent[6] < 0.5
                  and self.point_route_latest_contact_distance_m is not None
                  and self.point_route_latest_contact_distance_m
                      > self.args.point_route_close_distance_m):
                latent[6] = 1.0
            elif self.args.point_route_close_latch and latent[6] < 0.5:
                self.point_route_latched_closed = True
                print("[eiwam-rlbench] point-route close latch "
                      f"step={self.policy_step} "
                      f"predicted_distance_m={self.point_route_latest_contact_distance_m:.4f}",
                      flush=True)
        # A close command must persist long enough for the physical gripper
        # to finish moving.  This hysteresis is task-agnostic and does not
        # alter target poses or use simulator task state.
        if self.args.gripper_close_hold_steps > 0:
            if latent[6] < 0.5:
                self.gripper_close_hold_remaining = max(
                    self.gripper_close_hold_remaining,
                    self.args.gripper_close_hold_steps,
                )
            if self.gripper_close_hold_remaining > 0:
                latent[6] = 0.0
                self.gripper_close_hold_remaining -= 1
        latent[:3] *= float(self.args.translation_gain)
        if (
            self.task_name == "reach_target"
            and self.grounded_target_xyz is not None
            and self.args.reach_target_servo_weight > 0.0
        ):
            target_delta = self.grounded_target_xyz - ee_pose[:3]
            target_distance = float(np.linalg.norm(target_delta))
            if target_distance > self.args.reach_target_max_step > 0.0:
                target_delta *= self.args.reach_target_max_step / target_distance
            weight = float(np.clip(self.args.reach_target_servo_weight, 0.0, 1.0))
            latent[:3] = (1.0 - weight) * latent[:3] + weight * target_delta
        if (
            self.task_name in self.visual_recovery_tasks
            and self.visual_recovery_remaining == 0
            and self.visual_recovery_cooldown_remaining == 0
            and self.policy_step >= self.args.visual_recovery_min_step
            and detect_ee_stagnation(
                self.ee_history,
                self.args.visual_recovery_window,
                self.args.visual_recovery_threshold,
            )
        ):
            probe, distance, angle, visual_distance, progress = (
                self._visual_recovery_latent(
                    ee_pose, float(message.get("gripper", 1.0))
                )
            )
            if probe is not None:
                self.visual_recovery_remaining = self.args.visual_recovery_horizon
                print(
                    "[eiwam-rlbench] train-only visual recovery triggered "
                    f"task={self.task_name} step={self.policy_step} nearest_m={distance:.4f} "
                    f"nearest_rad={angle if angle is not None else float('nan'):.4f} "
                    f"visual_cos={visual_distance if visual_distance is not None else float('nan'):.4f} "
                    f"progress={progress if progress is not None else float('nan'):.4f}",
                    flush=True,
                )
        if self.visual_recovery_remaining > 0:
            recovery, _, _, _, progress = self._visual_recovery_latent(
                ee_pose, float(message.get("gripper", 1.0))
            )
            if recovery is not None:
                weight = float(np.clip(self.args.visual_recovery_weight, 0.0, 1.0))
                latent[:6] = (1.0 - weight) * latent[:6] + weight * recovery[:6]
                if self.args.visual_recovery_use_expert_gripper:
                    latent[6] = recovery[6]
                if progress is not None:
                    self.visual_recovery_progress = max(
                        self.visual_recovery_progress, float(progress)
                    )
            self.visual_recovery_remaining -= 1
            if self.visual_recovery_remaining == 0:
                self.visual_recovery_cooldown_remaining = (
                    self.args.visual_recovery_cooldown
                )
        if (
            self.task_name in self.contact_recovery_tasks
            and self.contact_recovery_remaining == 0
            and self.contact_recovery_cooldown_remaining == 0
            and self.policy_step >= self.args.contact_recovery_min_step
            and detect_ee_stagnation(
                self.ee_history,
                self.args.contact_recovery_window,
                self.args.contact_recovery_threshold,
            )
        ):
            probe, distance, angle, progress = self._contact_recovery_latent(
                ee_pose, float(message.get("gripper", 1.0))
            )
            if probe is not None:
                self.contact_recovery_remaining = self.args.contact_recovery_horizon
                self.contact_recovery_trigger_count += 1
                print(
                    "[eiwam-rlbench] train-only contact recovery triggered "
                    f"task={self.task_name} step={self.policy_step} nearest_m={distance:.4f} "
                    f"nearest_rad={angle if angle is not None else float('nan'):.4f} "
                    f"progress={progress if progress is not None else float('nan'):.4f}",
                    flush=True,
                )
        if self.contact_recovery_remaining > 0:
            recovery, _, _, progress = self._contact_recovery_latent(
                ee_pose, float(message.get("gripper", 1.0))
            )
            if recovery is not None:
                weight = float(np.clip(self.args.contact_recovery_weight, 0.0, 1.0))
                latent[:6] = (1.0 - weight) * latent[:6] + weight * recovery[:6]
                if self.args.contact_recovery_use_expert_gripper:
                    latent[6] = recovery[6]
                if progress is not None:
                    self.contact_recovery_progress = max(
                        self.contact_recovery_progress, float(progress)
                    )
            self.contact_recovery_remaining -= 1
            if self.contact_recovery_remaining == 0:
                self.contact_recovery_cooldown_remaining = self.args.contact_recovery_cooldown
        translation_limit = np.asarray(
            self.safety.get("translation_abs_q999_xyz", [np.inf, np.inf, np.inf]),
            dtype=np.float32,
        )
        if not is_keypose_action:
            latent[:3] = np.clip(latent[:3], -translation_limit, translation_limit)
        latent[3:6] *= float(self.args.rotation_gain)
        if self.task_name in self.position_only_tasks:
            latent[3:6] = 0.0
        rotation_limit = float(self.safety.get("rotation_norm_q999", np.inf))
        rotation_norm = float(np.linalg.norm(latent[3:6]))
        if (
            not is_keypose_action
            and np.isfinite(rotation_limit)
            and rotation_norm > rotation_limit > 0.0
        ):
            latent[3:6] *= rotation_limit / rotation_norm
        latent, latent_recovered = recover_finite_latent_action(
            latent, float(message.get("gripper", 1.0))
        )
        if latent_recovered:
            self.invalid_action_streak += 1
            if self.invalid_action_streak > 1:
                raise ValueError("RLBench policy produced consecutive non-finite latent actions")
            self.chunk = None
            self.chunk_index = 0
            self.keypose_route_remaining = 0
            print(
                f"[eiwam-rlbench] replaced one non-finite latent action with a hold "
                f"task={self.task_name} step={self.policy_step}",
                flush=True,
            )
        absolute = self.action_adapter.latent_action_to_absolute(latent, ee_pose)
        if self.task_name in self.position_only_tasks:
            absolute[3:7] = ee_pose[3:7]
        workspace = self.safety.get("task_workspace", {}).get(
            self.task_name, self.safety.get("global_workspace")
        )
        if workspace:
            absolute[:3] = np.clip(
                absolute[:3],
                np.asarray(workspace["lower_xyz"], dtype=np.float32),
                np.asarray(workspace["upper_xyz"], dtype=np.float32),
            )
        if not np.all(np.isfinite(absolute)):
            if not latent_recovered:
                self.invalid_action_streak += 1
            if self.invalid_action_streak > 1:
                raise ValueError("RLBench policy produced consecutive non-finite actions")
            absolute = np.concatenate((
                ee_pose[:7], [float(message.get("gripper", 1.0))]
            )).astype(np.float32)
            self.chunk = None
            self.chunk_index = 0
            self.keypose_route_remaining = 0
            print(
                f"[eiwam-rlbench] replaced one non-finite action with a hold "
                f"task={self.task_name} step={self.policy_step}",
                flush=True,
            )
        else:
            if not latent_recovered:
                self.invalid_action_streak = 0
        self.action_adapter.assert_action_contract(absolute)
        return {"action": absolute.astype(float).tolist()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-checkpoint", type=Path, required=True)
    parser.add_argument("--onpolicy-route-gate-checkpoint", type=Path, default=None)
    parser.add_argument("--waypoint-action-mixer-checkpoint", type=Path, default=None)
    parser.add_argument("--contact-goal-adapter-checkpoint", type=Path, default=None)
    parser.add_argument("--wrist-contact-gate-checkpoint", type=Path, default=None)
    parser.add_argument("--wrist-contact-gate-threshold", type=float, default=0.9)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12710)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--chunk-exec-steps", type=int, default=1)
    parser.add_argument(
        "--observation-image-size", type=int, default=None,
        help="Optional raw RGB size for spatial grids; the frozen visual encoder stays at the trained size.",
    )
    parser.add_argument("--translation-gain", type=float, default=1.0)
    parser.add_argument("--rotation-gain", type=float, default=1.0)
    parser.add_argument("--position-only-tasks", nargs="*", default=[])
    parser.add_argument("--gripper-latch-tasks", nargs="*", default=[])
    parser.add_argument("--gripper-close-hold-steps", type=int, default=0)
    parser.add_argument("--point-route-diagnostic-interval", type=int, default=0)
    parser.add_argument("--point-route-diagnostic-dir", type=Path, default=None)
    parser.add_argument("--point-route-close-distance-m", type=float, default=0.0)
    parser.add_argument("--point-route-grid-size-override", type=int, default=0,
                        help="Diagnostic point-grid densification; 0 uses checkpoint training grid.")
    parser.add_argument("--point-route-close-latch", action="store_true")
    parser.add_argument("--point-route-world-scale", type=float, default=1.0,
                        help="Ablation knob: 0 disables the trained frozen-WAM context residual.")
    parser.add_argument("--correction-gate-tasks", nargs="*", default=[])
    parser.add_argument("--correction-gate-window", type=int, default=12)
    parser.add_argument("--correction-gate-threshold", type=float, default=0.008)
    parser.add_argument("--correction-gate-min-step", type=int, default=40)
    parser.add_argument("--correction-gate-horizon", type=int, default=32)
    parser.add_argument("--correction-gate-cooldown", type=int, default=20)
    parser.add_argument("--correction-gate-scale", type=float, default=1.0)
    parser.add_argument("--correction-gate-after-contact-recovery", action="store_true")
    parser.add_argument("--keypose-route-checkpoint", type=Path, default=None)
    parser.add_argument("--learned-action-branch-gate-checkpoint", type=Path,
                        default=None)
    parser.add_argument("--keypose-route-tasks", nargs="*", default=[])
    parser.add_argument(
        "--keypose-route-task-checkpoint",
        action="append",
        default=[],
        metavar="TASK=PATH",
        help="repeatable task-isolated PointRoute-v4 action head",
    )
    parser.add_argument(
        "--keypose-route-task-config",
        action="append",
        default=[],
        metavar="TASK=WINDOW,THRESHOLD,MIN,HORIZON,COOLDOWN,MAX,LIMIT,ACTION,ADVANCE",
        help="repeatable task-isolated trigger and action configuration",
    )
    parser.add_argument("--keypose-route-window", type=int, default=12)
    parser.add_argument("--keypose-route-threshold", type=float, default=0.008)
    parser.add_argument("--keypose-route-min-step", type=int, default=40)
    parser.add_argument("--keypose-route-horizon", type=int, default=4)
    parser.add_argument("--keypose-route-cooldown", type=int, default=20)
    parser.add_argument(
        "--keypose-route-max-triggers", type=int, default=0,
        help="maximum macro-route activations per episode; zero preserves unlimited routing",
    )
    parser.add_argument("--keypose-route-limit-scale", type=float, default=1.0)
    parser.add_argument("--keypose-route-action-scale", type=float, default=1.0)
    parser.add_argument(
        "--keypose-route-progress-max-advance", type=float, default=0.15,
        help="maximum monotonic phase increase per routed observation for PointRoute-v4",
    )
    parser.add_argument("--trajectory-route-root", type=Path, default=None)
    parser.add_argument("--trajectory-route-tasks", nargs="*", default=[])
    parser.add_argument(
        "--learned-contact-recovery-checkpoint", type=Path, default=None
    )
    parser.add_argument(
        "--learned-contact-recovery-tasks", nargs="*", default=[]
    )
    parser.add_argument(
        "--learned-contact-recovery-threshold", type=float, default=0.60
    )
    parser.add_argument(
        "--learned-contact-recovery-min-deviation-m", type=float, default=0.004
    )
    parser.add_argument(
        "--learned-contact-recovery-min-progress", type=float, default=0.20
    )
    parser.add_argument(
        "--learned-contact-recovery-max-progress", type=float, default=0.88
    )
    parser.add_argument(
        "--learned-contact-recovery-weight", type=float, default=1.0
    )
    parser.add_argument(
        "--learned-contact-recovery-min-stall-count", type=int, default=0
    )
    parser.add_argument(
        "--learned-contact-recovery-observed-progress-reference",
        action="store_true",
    )
    parser.add_argument(
        "--learned-contact-recovery-geometric-regrasp",
        action="store_true",
    )
    parser.add_argument(
        "--learned-contact-recovery-max-triggers", type=int, default=0
    )
    parser.add_argument(
        "--learned-contact-recovery-max-step", type=float, default=0.0
    )
    parser.add_argument(
        "--learned-contact-recovery-max-rotation", type=float, default=0.0
    )
    parser.add_argument(
        "--learned-contact-recovery-hysteresis-steps", type=int, default=0
    )
    parser.add_argument(
        "--learned-contact-recovery-hysteresis-decay", type=float, default=0.5
    )
    parser.add_argument(
        "--trajectory-route-toilet-grasp-ridge",
        type=Path,
        default=None,
        help="train-only RGB-D ridge artifact for bounded toilet-seat route alignment",
    )
    parser.add_argument(
        "--trajectory-route-toilet-grasp-ridge-tasks",
        nargs="+",
        default=("toilet_seat_up",),
        help="toilet-seat task allowlist for the configured ridge artifact",
    )
    parser.add_argument(
        "--trajectory-route-toilet-grasp-ridge-task-checkpoint",
        action="append",
        default=[],
        help=(
            "task-specific train-only ridge as TASK=PATH; may be repeated to "
            "compose isolated adapters without replacing the shared body"
        ),
    )
    parser.add_argument(
        "--trajectory-route-toilet-grasp-ridge-max-shift",
        type=float,
        default=0.05,
        help="maximum XY correction applied by the toilet-seat ridge in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-grasp-ridge",
        type=Path,
        default=None,
        help="train-only RGB-D object-frame ridge for OpenFridge route alignment",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-grasp-ridge-max-shift",
        type=float,
        default=0.05,
        help="maximum XY OpenFridge object-frame correction in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-grasp-ridge-max-apply-norm",
        type=float,
        default=0.0,
        help=(
            "apply the OpenFridge correction only when its raw XY norm is at most "
            "this many metres; zero disables confidence gating"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-grasp-ridge-fusion-override",
        type=float,
        default=0.0,
        help="optional runtime fusion in (0, 1]; zero uses the train-only artifact value",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-grasp-ridge-min-retrieval-distance",
        type=float,
        default=0.0,
        help=(
            "apply OpenFridge object-frame alignment only when the selected "
            "route distance is at least this value"
        ),
    )
    parser.add_argument(
        "--trajectory-route-wam-residual-tasks",
        nargs="*",
        default=[],
        help=(
            "task subset using the learned EI-WAM action as a bounded residual "
            "around the retrieved train-only trajectory prior"
        ),
    )
    parser.add_argument(
        "--trajectory-route-wam-residual-weight",
        type=float,
        default=0.0,
        help="directional weight of the learned EI-WAM residual in routed actions",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-checkpoint",
        type=Path,
        default=None,
        help=(
            "optional PointRoute-v4 phase estimator fitted on optimization "
            "episodes 0-63 and selected only on episodes 64-71"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-task-checkpoint",
        action="append",
        default=[],
        metavar="TASK=PATH",
        help=(
            "repeatable task-isolated PointRoute-v4 progress head; later tasks "
            "do not overwrite progress heads already routed to other tasks"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-tasks",
        nargs="*",
        default=[],
        help=(
            "optional task subset receiving observation-progress behavior; "
            "defaults to all enabled trajectory-route tasks"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-anchor-tasks",
        nargs="*",
        default=[],
        help="optional task subset receiving observation-progress cursor anchoring",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-recovery-tasks",
        nargs="*",
        default=[],
        help="optional task subset receiving learned-progress stall recovery",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-recovery-route-indices",
        nargs="*",
        type=int,
        default=[],
        help=(
            "optional optimization-only trajectory indices allowed to receive "
            "learned-progress stall recovery"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        nargs="*",
        default=[],
        help="optional task subset receiving cursor-stall route recovery",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-cursor-stall-recovery-route-indices",
        nargs="*",
        type=int,
        default=[],
        help=(
            "optional optimization-only trajectory indices allowed to receive "
            "cursor-stall route recovery"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-max-advance",
        type=float,
        default=0.05,
        help="maximum monotonic normalized phase advance per live observation",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-slack-frames",
        type=int,
        default=8,
        help="symmetric route-frame window retained around observed phase",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-anchor",
        action="store_true",
        help="bound the trajectory cursor to a live observation-progress window",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-forward-only-tasks",
        nargs="*",
        default=[],
        help=(
            "task subset whose observation-progress anchor cannot rewind an "
            "already executed route cursor; pending gripper transitions remain guarded"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-forward-only-route-indices",
        nargs="*",
        type=int,
        default=[],
        help=(
            "optional optimization-only episode mask for task-specific "
            "forward-only visual anchoring"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-postrelease-forward-only-tasks",
        nargs="*",
        default=[],
        help=(
            "task subset whose visual anchor becomes forward-only only after "
            "an executed close-then-open gripper sequence"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-reset-on-alternate-tasks",
        nargs="*",
        default=[],
        help=(
            "task subset that clears cached observation progress while a newly "
            "selected train-only alternate route returns to its start pose"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-recovery",
        action="store_true",
        help=(
            "switch to the next train-only retrieved route when learned live "
            "progress remains stagnant"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-cursor-stall-recovery",
        action="store_true",
        help=(
            "switch route only when its cursor is stagnant and learned visual "
            "progress still indicates an incomplete task"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-window",
        type=int,
        default=32,
        help="consecutive stagnant observations required before route switching",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-min-step",
        type=int,
        default=40,
        help="earliest policy step at which observation-stall recovery may fire",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-min-delta",
        type=float,
        default=0.005,
        help="minimum normalized observed-progress gain that resets stall patience",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-cursor-stall-window",
        type=int,
        default=32,
        help="consecutive non-advancing route cursors required before recovery",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-incomplete-threshold",
        type=float,
        default=0.98,
        help="maximum learned progress treated as visibly incomplete",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-task-incomplete-threshold",
        action="append",
        default=[],
        metavar="TASK=FLOAT",
        help=(
            "repeatable task-isolated override for the cursor-stall incomplete "
            "threshold; preserves accepted recovery behavior on other tasks"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-task-stall-min-step",
        action="append",
        default=[],
        metavar="TASK=INT",
        help=(
            "repeatable task-isolated recovery start step; avoids changing "
            "accepted timing on other routed tasks"
        ),
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-checkpoint",
        type=Path,
        default=None,
        help=(
            "optional visual-only task-outcome estimator fitted on optimization "
            "episodes 0-63 and selected only on episodes 64-71"
        ),
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-recovery",
        action="store_true",
        help=(
            "after a retrieved route reaches its terminal dwell, switch to the "
            "next train-only route only if RGB-D predicts an incomplete outcome"
        ),
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-threshold",
        type=float,
        default=0.5,
        help="outcome probability below which a terminal observation is incomplete",
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-use-checkpoint-thresholds",
        action="store_true",
        help="use per-task thresholds selected on the fixed calibration split",
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-terminal-dwell",
        type=int,
        default=8,
        help="terminal route actions required before evaluating visual outcome",
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-confirmations",
        type=int,
        default=2,
        help="consecutive incomplete terminal observations required before retry",
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-replay-current-if-no-alternate",
        action="store_true",
        help="replay the aligned current route when no alternate route is available",
    )
    parser.add_argument(
        "--trajectory-route-visual-outcome-max-current-replays",
        type=int,
        default=2,
        help="maximum visual-failure-triggered current-route replays per rollout",
    )
    parser.add_argument(
        "--trajectory-route-terminal-feature-capture-dir",
        type=Path,
        default=None,
        help=(
            "optional diagnostic output for policy-visible terminal RGB-D point "
            "features; intended only for fixed development calibration seeds"
        ),
    )
    parser.add_argument(
        "--trajectory-route-terminal-feature-capture-stride",
        type=int,
        default=8,
        help="terminal dwell interval between captured policy-visible features",
    )
    parser.add_argument(
        "--trajectory-route-metric-checkpoint",
        type=Path,
        default=None,
        help=(
            "optional train-only sparse-route metric; its stored CV-selected "
            "blend weight augments, but does not replace, original retrieval"
        ),
    )
    parser.add_argument(
        "--trajectory-route-outcome-checkpoint",
        type=Path,
        default=None,
        help=(
            "optional selection-only closed-loop route-success scorer; its "
            "stored CV blend preserves raw retrieval when no gain is found"
        ),
    )
    parser.add_argument(
        "--trajectory-route-max-train-episode-index", type=int, default=79,
        help="hard boundary excluding train-heldout episode indices 80-89",
    )
    parser.add_argument("--trajectory-route-grid-size", type=int, default=16)
    parser.add_argument("--trajectory-route-lookahead", type=int, default=2)
    parser.add_argument("--trajectory-route-search-back", type=int, default=2)
    parser.add_argument("--trajectory-route-search-ahead", type=int, default=16)
    parser.add_argument("--trajectory-route-orientation-weight", type=float, default=0.04)
    parser.add_argument("--trajectory-route-gripper-mismatch", type=float, default=0.03)
    parser.add_argument("--trajectory-route-max-step", type=float, default=0.035)
    parser.add_argument("--trajectory-route-max-rotation", type=float, default=0.20)
    parser.add_argument(
        "--trajectory-route-plug-contact-max-step",
        type=float,
        default=0.0,
        help=(
            "optional translation limit used only for PlugCharger routes selected "
            "by --trajectory-route-plug-contact-margin-route-indices"
        ),
    )
    parser.add_argument(
        "--trajectory-route-terminal-rewind-after",
        type=int,
        default=0,
        help="rewind a completed route after this many unsuccessful terminal actions",
    )
    parser.add_argument(
        "--trajectory-route-rank",
        type=int,
        default=0,
        help="zero-based rank among generic observation-retrieved train trajectories",
    )
    parser.add_argument(
        "--trajectory-route-alternate-after",
        type=int,
        default=0,
        help="switch to the next observation-ranked route after terminal nontermination",
    )
    parser.add_argument(
        "--trajectory-route-max-candidates",
        type=int,
        default=1,
        help="maximum train-only route candidates available to closed-loop recovery",
    )
    parser.add_argument(
        "--trajectory-route-alternate-tasks",
        nargs="*",
        default=(),
        help=(
            "optional trajectory-route task allowlist for terminal alternate-route "
            "recovery; omission preserves the legacy global behavior"
        ),
    )
    parser.add_argument(
        "--trajectory-route-alternate-max-candidates",
        type=int,
        default=0,
        help=(
            "task-local candidate-count override for tasks selected by "
            "--trajectory-route-alternate-tasks; zero keeps the global count"
        ),
    )
    parser.add_argument(
        "--trajectory-route-terminal-extension",
        type=float,
        default=0.0,
        help="extend the final train-trajectory motion direction by this many metres",
    )
    parser.add_argument(
        "--trajectory-route-terminal-extension-tasks",
        nargs="*",
        default=(),
        help="optional task allowlist for the generic terminal extension",
    )
    parser.add_argument(
        "--trajectory-route-terminal-extension-route-indices",
        nargs="*",
        type=int,
        default=(),
        help="optional train-route allowlist for the generic terminal extension",
    )
    parser.add_argument(
        "--trajectory-route-contact-dwells",
        action="store_true",
        help="hold generic grasp and release contact poses until observed execution",
    )
    parser.add_argument(
        "--trajectory-route-pick-route-grasp-alignment",
        action="store_true",
        help=(
            "align PickAndLift to the selected train route's own RGB-D "
            "object-centroid-to-contact offset"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-wrist-grasp-alignment",
        action="store_true",
        help=(
            "retain front-view route retrieval but align PickAndLift contact "
            "from the initial wrist RGB-D object centroid and train-only offset"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-observed-regrasp",
        action="store_true",
        help=(
            "after PickAndLift non-completion, reobserve the object in front "
            "RGB-D and replay one train route with a bounded XY cross search"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-object-only-route",
        action="store_true",
        help=(
            "factor PickAndLift routing: retrieve the grasp route from object "
            "geometry only while retaining separate visible target alignment"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-object-axis-weight",
        type=float,
        default=0.0,
        help=(
            "add this many metres per radian of observable red-object major-axis "
            "mismatch to PickAndLift route retrieval; zero preserves legacy routing"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-grasp-height-offset",
        type=float,
        default=0.0,
        help=(
            "bounded PickAndLift RGB-D grasp-height correction in metres; "
            "zero preserves the train-only median contact calibration"
        ),
    )
    parser.add_argument(
        "--trajectory-route-pick-final-alignment-max-shift",
        type=float,
        default=0.15,
        help=(
            "maximum visible-target endpoint correction for PickAndLift in metres; "
            "the correction is interpolated along the demonstrated post-grasp route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-handle-alignment",
        action="store_true",
        help="align slide-cabinet grasp/pull from OOD-gated wrist RGB-D handle geometry",
    )
    parser.add_argument(
        "--trajectory-route-slide-alignment-max-shift",
        type=float,
        default=0.035,
        help="maximum train-prior-consistent slide handle correction in metres",
    )
    parser.add_argument(
        "--trajectory-route-slide-global-fallback-max-shift",
        type=float,
        default=0.0,
        help="optional wider train-prior handle fallback; zero disables it",
    )
    parser.add_argument(
        "--trajectory-route-slide-wide-alignment-z-correction",
        type=float,
        default=None,
        help=(
            "optional route-isolated vertical correction for wide slide "
            "handle alignment, in metres"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-low-distance-rank2-threshold",
        type=float,
        default=0.0,
        help=(
            "start from the third-ranked slide route only when the nearest "
            "initial-observation distance is at or below this value; zero "
            "disables the sparse gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-rank1-initial-route-indices",
        nargs="*",
        type=int,
        default=[],
        help=(
            "optimization-only SlideCabinet routes whose initial top-1 match "
            "is replaced by the second-ranked training route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-pull-position-only-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only route indices that hold the observed wrist "
            "orientation after the slide handle closes"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-pull-max-step",
        type=float,
        default=0.0,
        help=(
            "optional smaller Cartesian step after the slide gripper closes; "
            "active only for configured pull-position-only train routes"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-broad-handle-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only route indices that enable a wider, "
            "geometry-gated silver-handle detector"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-broad-handle-grasp-reference-index",
        type=int,
        default=-1,
        help=(
            "optional train-only route whose world-frame handle-to-grasp "
            "offset is transferred during broad handle recovery"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-alignment-quantize-route-indices",
        nargs="*",
        type=int,
        default=(),
        help="optional train-route allowlist for robust alignment quantization",
    )
    parser.add_argument(
        "--trajectory-route-slide-alignment-quantization",
        type=float,
        default=0.0,
        help="alignment correction quantization in metres; zero disables it",
    )
    parser.add_argument(
        "--trajectory-route-slide-preclose-reach-gate",
        type=float,
        default=0.0,
        help=(
            "require observed slide-grasp pose error below this many metres "
            "before closing; zero disables it"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-pull-extension",
        type=float,
        default=0.0,
        help="extend the demonstrated pre-release cabinet pull by this many metres",
    )
    parser.add_argument(
        "--trajectory-route-slide-wide-recovery-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only route allowlist for wide handle alignment, "
            "pre-close dwell, and pull extension"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-outcome-diagnostics",
        action="store_true",
        help=(
            "log action-identical wrist RGB-D cabinet-handle visibility and "
            "world displacement across grasp/pull/release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-pull-completion",
        action="store_true",
        help=(
            "before release, extend at most 40 mm only when wrist RGB-D shows "
            "the cabinet handle remains attached but moved under 60 mm"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-release-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-route allowlist that releases at the current EE "
            "pose once wrist RGB-D verifies at least 60 mm handle motion"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-release-displacement",
        type=float,
        default=0.060,
        help=(
            "minimum wrist-RGB-D handle displacement before a masked "
            "pose-held release, in metres"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-release-confirmations",
        type=int,
        default=1,
        help=(
            "number of consecutive wrist-RGB-D displacement observations "
            "required before a masked Slide release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-axis-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-route allowlist that aligns remaining Slide pull "
            "motion to a wrist-RGB-D-observed handle axis"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-observed-axis-min-displacement",
        type=float,
        default=0.025,
        help="minimum handle motion used to lock the observed Slide axis",
    )
    parser.add_argument(
        "--trajectory-route-slide-pose-gated-forward-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-route allowlist whose monotonic cursor advances "
            "only when the live EE reaches a later demonstrated pose"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-pose-gated-side-entry-lead-frames",
        type=int,
        default=21,
        help="train-frame lead used for collision-safe Slide side entry",
    )
    parser.add_argument(
        "--trajectory-route-slide-pose-gated-staged-side-entry",
        action="store_true",
        help="separate Slide side-entry descent and wrist rotation",
    )
    parser.add_argument(
        "--trajectory-route-slide-pose-gated-yaw-offset-rad",
        type=float,
        default=0.0,
        help="route-local wrist yaw offset applied from Slide side entry onward",
    )
    parser.add_argument(
        "--trajectory-route-slide-forced-route-index",
        type=int,
        default=-1,
        help="diagnostic train-only Slide episode override; -1 keeps retrieval",
    )
    parser.add_argument(
        "--trajectory-route-slide-forced-route-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only initial-retrieval allowlist that gates the "
            "Slide forced-route override"
        ),
    )
    parser.add_argument(
        "--trajectory-route-slide-temporal-static-alignment-route-indices",
        nargs="*",
        type=int,
        default=(),
        help="train-route allowlist using two-frame world-static handle filtering",
    )
    parser.add_argument(
        "--trajectory-route-slide-scene-yaw-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "train-route allowlist using front RGB-D cabinet geometry for "
            "rigid SE(2) trajectory alignment"
        ),
    )
    parser.add_argument(
        "--trajectory-route-umbrella-grasp-alignment",
        action="store_true",
        help=(
            "align TakeUmbrella's grasp XY from train-calibrated front RGB-D "
            "handle geometry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-umbrella-grasp-alignment-tasks",
        nargs="*",
        default=(),
        help=(
            "optionally restrict RGB-D umbrella grasp alignment to named umbrella "
            "tasks; empty preserves the legacy all-umbrella-task behavior"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-grasp-yaw-alignment",
        action="store_true",
        help=(
            "rotate the pre-grasp PutUmbrella route to the observed RGB-D handle "
            "axis, then smoothly return to the demonstrated insertion frame"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-body-route-alignment",
        action="store_true",
        help=(
            "use train-only RGB-D umbrella-body centre/axis geometry for sparse "
            "route retrieval and translation alignment"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-body-missing-baseline-fallback",
        action="store_true",
        help=(
            "fall back to the uncorrected frozen-body Put trajectory when "
            "ordinary RGB-D cannot recover the umbrella body geometry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-scene-route-alignment",
        action="store_true",
        help=(
            "route PutUmbrella by train-only RGB-D umbrella-to-stand relative "
            "geometry before rigid grasp alignment"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-geometry-knn-endpoint",
        action="store_true",
        help=(
            "predict PutUmbrella's stand-relative release endpoint with a "
            "robust KNN fitted only to trajectory-route training episodes"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-geometry-knn-neighbors",
        type=int,
        default=1,
        help="number of train-only geometry neighbors used for the Put endpoint",
    )
    parser.add_argument(
        "--trajectory-route-put-scene-route-centre-weight", type=float, default=0.25,
    )
    parser.add_argument(
        "--trajectory-route-put-scene-route-axis-weight", type=float, default=1.0,
    )
    parser.add_argument(
        "--trajectory-route-put-scene-route-target-weight", type=float, default=8.0,
    )
    parser.add_argument(
        "--trajectory-route-put-body-rank1-translation-threshold",
        type=float,
        default=0.0,
        help=(
            "select the second body-geometry route only when it has the smaller "
            "axis error and the nearest route requires more than this XY shift"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-body-rank2-axis-threshold",
        type=float,
        default=0.0,
        help=(
            "select the third body-geometry route when the nearest route is "
            "nearly axis-aligned but still requires a large XY shift"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-body-rank2-translation-threshold",
        type=float,
        default=0.0,
        help="minimum nearest-route XY shift for the rank-2 body fallback",
    )
    parser.add_argument(
        "--trajectory-route-put-release-guard",
        action="store_true",
        help=(
            "use train-only front stand calibration and wrist/z/stability evidence "
            "before releasing put_umbrella_in_umbrella_stand"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-delta-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse dynamics checkpoint that verifies a planned "
            "PutUmbrella release from frozen front+wrist latent transitions"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-delta-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse dynamics checkpoint that verifies a planned "
            "PlugCharger release from frozen front+wrist latent transitions"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-delta-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse dynamics checkpoint for visual-action pull "
            "correction on OpenFridge"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-delta-expert-secondary",
        type=Path,
        default=None,
        help=(
            "second train-only OpenFridge expert used only for action uncertainty"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-head",
        action="store_true",
        help="activate the tiny OpenFridge action head after visual progress stalls",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-stall-steps",
        type=int,
        default=8,
        help="policy-visible progress-stall steps before action-head activation",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-max-steps",
        type=int,
        default=16,
        help="maximum OpenFridge action-head pulses in one rollout",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-weight",
        type=float,
        default=0.35,
        help="direction blend weight of the OpenFridge action head",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-max-step",
        type=float,
        default=0.012,
        help="maximum translation norm emitted by the OpenFridge head",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only nearest-route regions allowed to activate the "
            "OpenFridge action head"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-dualview-action-max-disagreement",
        type=float,
        default=0.0,
        help=(
            "maximum translation disagreement between two train-only action heads; "
            "zero disables uncertainty rejection"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-counterfactual-gate",
        action="store_true",
        help=(
            "score the proposed action by its train-route future-latent prediction"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-counterfactual-min-gain",
        type=float,
        default=0.0,
        help=(
            "minimum reduction in predicted train-route future-latent MAE required "
            "to execute the OpenFridge action proposal"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-release-threshold",
        type=float,
        default=0.5,
        help="minimum predicted imminent-release probability for PlugCharger",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-max-block-steps",
        type=int,
        default=3,
        help=(
            "maximum closed-gripper dwell commands before the Plug sparse "
            "dynamics gate falls back to the accepted release action"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-candidate-planner",
        action="store_true",
        help=(
            "rank symmetric socket-plane micro-corrections with the train-only "
            "Plug future-dynamics expert after a policy-visible terminal stall"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-precontact-planner",
        action="store_true",
        help=(
            "use the train-only future-dynamics expert to choose one smooth "
            "terminal-route residual before Plug socket contact"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-candidate-stall-steps",
        type=int,
        default=8,
        help="unchanged blocked terminal commands before learned candidate planning",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-candidate-hold-steps",
        type=int,
        default=8,
        help="closed-loop commands allocated to each learned-ranked correction",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-candidate-offset",
        type=float,
        default=0.0025,
        help="base socket-plane correction magnitude in metres (maximum is 6x)",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-action-head",
        action="store_true",
        help=(
            "activate the train-only tiny inverse-action head after a "
            "policy-visible Plug terminal stall"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-action-stall-steps",
        type=int,
        default=4,
        help="unchanged blocked terminal commands before action-head activation",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-action-max-steps",
        type=int,
        default=32,
        help="maximum learned terminal micro-actions in one rollout",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-action-weight",
        type=float,
        default=1.0,
        help="blend weight of the learned action proposal over the route action",
    )
    parser.add_argument(
        "--trajectory-route-plug-dualview-action-max-step",
        type=float,
        default=0.012,
        help="maximum translation norm of one learned terminal action in metres",
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-release-threshold",
        type=float,
        default=0.5,
        help="minimum predicted imminent-release probability for PutUmbrella",
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-max-block-steps",
        type=int,
        default=3,
        help=(
            "maximum closed-gripper dwell commands before the sparse dynamics "
            "gate falls back to the accepted release action"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-action-head",
        action="store_true",
        help=(
            "apply a bounded train-only inverse-action pulse immediately "
            "before the demonstrated PutUmbrella release transition"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-action-max-steps",
        type=int,
        default=2,
        help="maximum closed-gripper insertion pulses before accepted release",
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-action-weight",
        type=float,
        default=1.0,
        help="blend weight of the learned Put action over the route action",
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-action-max-step",
        type=float,
        default=0.012,
        help="maximum translation norm of one Put action pulse in metres",
    )
    parser.add_argument(
        "--trajectory-route-put-relative-residual-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse expert that corrects a Put route action from "
            "the live-to-reference frozen-visual residual"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse expert that predicts the stand insertion endpoint "
            "from the observed closed-gripper carry state"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-min-remaining",
        type=int,
        default=8,
        help="minimum train-route frames before release for endpoint activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-max-remaining",
        type=int,
        default=40,
        help="maximum train-route frames before release for endpoint activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-max-correction",
        type=float,
        default=0.060,
        help="maximum accepted XYZ correction over the selected route endpoint",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-max-visual-z",
        type=float,
        default=50.0,
        help="maximum frozen-feature absolute z-score for endpoint activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-require-recovery",
        action="store_true",
        help=(
            "activate the carry endpoint expert only after the learned contact "
            "recovery has triggered in the current rollout"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-endpoint-replace-legacy-terminal",
        action="store_true",
        help=(
            "after endpoint-expert acceptance, disable terminal corrections "
            "calibrated for the unrecovered grasp transform"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-expert",
        type=Path,
        default=None,
        help=(
            "train-only sparse expert that predicts the Put release position "
            "and orientation from a closed-gripper carry observation"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-min-remaining",
        type=int,
        default=8,
        help="minimum train-route frames before release for SE(3) activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-max-remaining",
        type=int,
        default=40,
        help="maximum train-route frames before release for SE(3) activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-max-correction",
        type=float,
        default=0.060,
        help="maximum accepted XYZ correction over the selected route endpoint",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-orientation-only",
        action="store_true",
        help="preserve the selected route endpoint XYZ and adapt only orientation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-max-rotation",
        type=float,
        default=0.35,
        help="maximum accepted angular correction in radians",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-max-visual-z",
        type=float,
        default=50.0,
        help="maximum frozen-feature absolute z-score for SE(3) activation",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-require-recovery",
        action="store_true",
        help="activate the SE(3) expert only after contact recovery has triggered",
    )
    parser.add_argument(
        "--trajectory-route-put-carry-pose-replace-legacy-terminal",
        action="store_true",
        help=(
            "after SE(3)-expert acceptance, disable terminal corrections "
            "calibrated for the original grasp transform"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-relative-residual-max-steps",
        type=int,
        default=2,
        help="maximum route-relative insertion pulses before accepted release",
    )
    parser.add_argument(
        "--trajectory-route-put-relative-terminal-window",
        type=int,
        default=0,
        help=(
            "train-route frames before release where the sparse residual expert "
            "may provide repeated closed-loop terminal corrections; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-relative-residual-grasp-only",
        action="store_true",
        help="apply the relative residual only at the observed open-to-closed grasp transition",
    )
    parser.add_argument(
        "--trajectory-route-put-relative-propagate-grasp-delta",
        action="store_true",
        help="propagate the learned grasp translation residual to the pre-release pose",
    )
    parser.add_argument(
        "--trajectory-route-put-relative-persist-grasp-delta",
        action="store_true",
        help=(
            "persist the learned grasp-frame translation residual into the "
            "route final offset so carry and release remain geometrically consistent"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-relative-residual-weight",
        type=float,
        default=0.5,
        help="blend weight of the route-relative correction over the route action",
    )
    parser.add_argument(
        "--trajectory-route-put-relative-residual-max-step",
        type=float,
        default=0.012,
        help="maximum translation norm of one route-relative Put pulse",
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-regrasp",
        action="store_true",
        help=(
            "allow one bounded route regrasp after repeated high-confidence "
            "world-expert evidence that a closed-gripper release request has "
            "not reached the carry phase"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-dualview-regrasp-alternate-rank",
        action="store_true",
        help=(
            "when world evidence requests a regrasp, reselect the next-nearest "
            "train route from the same policy-visible RGB-D observation"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-settled-pose-fallback",
        action="store_true",
        help=(
            "allow PutUmbrella release after an observed closed gripper, a "
            "train-calibrated insertion pose, and stable EE dwell when the "
            "legacy wrist appearance signature is unavailable"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-settled-pose-fallback-route-indices",
        nargs="*",
        type=int,
        default=[],
        help=(
            "optional optimization-only route mask for settled-pose release fallback"
        ),
    )
    parser.add_argument(
        "--trajectory-route-umbrella-attachment-retry",
        action="store_true",
        help=(
            "retry TakeUmbrella once only when front RGB-D confirms that the "
            "closed grasp left the handle at its initial stand location"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-post-release-retry",
        action="store_true",
        help=(
            "after an authorized PutUmbrella release that does not terminate, "
            "reroute and regrasp once only when front RGB-D still detects the umbrella"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-body-attachment-retry",
        action="store_true",
        help=(
            "use the ordinary front RGB-D folded-body centre as a fail-closed "
            "PutUmbrella attachment reference when the small handle is not visible"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-sparse-pixel-adapter",
        type=Path,
        default=None,
        help=(
            "train-only sparse RGB-D pixel grasp adapter used only when the "
            "PutUmbrella route-alignment displacement exceeds its learned gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-sparse-pixel-adapter-tasks",
        nargs="+",
        default=("put_umbrella_in_umbrella_stand",),
        help="task allowlist for the train-only sparse RGB-D pixel adapter",
    )
    parser.add_argument(
        "--trajectory-route-put-endpoint-adapter",
        type=Path,
        default=None,
        help=(
            "train-only rotation-equivariant PutUmbrella endpoint adapter; "
            "activates only when the ordinary handle detector is missing"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-endpoint-max-correction",
        type=float,
        default=0.25,
        help=(
            "maximum observation-to-route XY correction accepted from the "
            "Put endpoint adapter; 0.25 preserves the previous behavior"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-endpoint-rank0-only",
        action="store_true",
        help=(
            "activate the train-only PutUmbrella endpoint adapter only when "
            "the observable sparse body router keeps its rank-0 route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-endpoint-overhead-approach",
        action="store_true",
        help=(
            "for large train-only endpoint corrections, move above the "
            "observed grasp point before descending vertically"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-endpoint-opposite-flip",
        action="store_true",
        help=(
            "rotate the local PutUmbrella route by 180 degrees when the "
            "train-only endpoint adapter selects the opposite body end"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-preclose-reach-gate",
        type=float,
        default=0.0,
        help=(
            "keep PutUmbrella's gripper open until the observed EE is within "
            "this many metres of its RGB-D calibrated grasp; zero disables it"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-height-calibration",
        action="store_true",
        help=(
            "use the strict train-only global EE release height for PutUmbrella; "
            "requires the release guard to gate opening"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-matched-geometry",
        action="store_true",
        help=(
            "preserve the selected train demonstration's stand-relative XY "
            "release geometry with robust train-only OOD gating"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-visual-alignment",
        action="store_true",
        help=(
            "align the held umbrella handle to the train-only stand-relative "
            "release geometry using live front RGB-D; falls back when unavailable"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-visual-height-only",
        action="store_true",
        help=(
            "retain PutUmbrella's staged v13 XY target but derive only its "
            "release height from live front RGB-D handle geometry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-visual-insertion-depth",
        type=float,
        default=0.0,
        help=(
            "additional downward insertion depth after live RGB-D handle "
            "alignment, bounded to 5 cm and zero by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-route-handle-geometry",
        action="store_true",
        help=(
            "use the selected train-only trajectory's handle-to-stand release "
            "geometry when it passes the robust global training envelope"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-position-tolerance",
        type=float,
        default=0.004,
        help="3-D insertion tolerance required before PutUmbrella release",
    )
    parser.add_argument(
        "--trajectory-route-put-contact-insertion-search",
        action="store_true",
        help=(
            "after RGB-D alignment stalls above a deeper insertion target, "
            "probe a bounded XY neighborhood while closed and release only "
            "after observed downward entry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-direct-tip-alignment",
        action="store_true",
        help=(
            "align the currently observed umbrella endpoint to the robust "
            "train-only stand-relative endpoint geometry before release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-drop-height",
        type=float,
        default=0.0,
        help=(
            "bounded height above the robust training release plane used by "
            "direct-tip alignment so gravity, rather than forced insertion, "
            "seats the umbrella"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-release-drop-xy-offset",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("DX", "DY"),
        help=(
            "bounded train-heldout diagnostic correction applied to the "
            "direct-tip gravity-drop XY target"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-online-tip-servo",
        action="store_true",
        help=(
            "calibrate a per-episode 2D handle-tip Jacobian with reversible "
            "closed-gripper high probes before PutUmbrella insertion"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-carry-tip-memory",
        action="store_true",
        help=(
            "remember sparse RGB-D umbrella tip geometry in the EE-local frame "
            "during closed-gripper transport and propagate it before release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-wrist-carry-servo",
        action="store_true",
        help=(
            "align the whole carried umbrella to train-only stand-relative "
            "wrist RGB-D geometry before release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-put-grasp-transform-compensation",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help=(
            "opt-in train-calibrated XYZ correction for PutUmbrella's carried-object "
            "grasp transform; applied in bounded steps before guarded release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-box-alignment",
        action="store_true",
        help=(
            "rigidly align open_box from the initial front RGB-D lid pose; "
            "disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-box-max-shift",
        type=float,
        default=0.08,
        help="OOD gate for the open-box rigid correction in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-alignment",
        action="store_true",
        help=(
            "enable train-calibrated local wrist RGB-D handle alignment and "
            "rigid hinge-frame rotation for open_fridge"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-alignment-min-retrieval-distance",
        type=float,
        default=0.0,
        help=(
            "activate OpenFridge RGB-D alignment only when the nearest "
            "train-route cosine distance is at least this value; zero "
            "preserves the original always-on behaviour"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-front-coarse-alignment",
        action="store_true",
        help=(
            "use bounded front RGB-D door/handle geometry to coarsely translate "
            "the approach before the local wrist RGB-D alignment"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-arc-extension",
        type=float,
        default=0.0,
        help=(
            "optional short hinge-circle terminal continuation in metres; "
            "zero preserves the demonstrated endpoint"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-arc-extension-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-route allowlist for the OpenFridge terminal arc; "
            "empty preserves the original task-wide behaviour"
        ),
    )
    parser.add_argument(
        "--trajectory-route-toilet-seat-arc-extension",
        type=float,
        default=0.0,
        help=(
            "optional short train-trajectory 3-D hinge-circle continuation "
            "for toilet_seat_up; zero preserves the demonstrated endpoint"
        ),
    )
    parser.add_argument(
        "--trajectory-route-toilet-seat-arc-extension-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-route allowlist for the ToiletSeatUp terminal arc"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-max-shift",
        type=float,
        default=0.10,
        help="OOD gate for the local open-fridge grasp correction in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-orientation-yaw-cap",
        type=float,
        default=0.0,
        help=(
            "opt-in cap in radians for applying the measured scene yaw to "
            "the open-fridge gripper; zero preserves the retrieved quaternion"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-stage-recovery",
        action="store_true",
        help=(
            "after a bounded unsuccessful endpoint dwell, open, retreat to a "
            "train-route clearance waypoint, and replay once; disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-relative-stall-rebase",
        action="store_true",
        help=(
            "once per OpenFridge rollout, translate the remaining selected "
            "train-only pull so its stalled route pose coincides with the live "
            "end-effector pose before trying another sparse route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-relative-stall-rebase-max-shift",
        type=float,
        default=0.12,
        help="maximum observation-derived OpenFridge route rebase in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-relative-stall-rebase-max-attempts",
        type=int,
        default=1,
        help="bounded number of observation-triggered relative route rebases",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-progress-route-splice",
        action="store_true",
        help=(
            "on a visually detected OpenFridge stall after grasp, splice the "
            "next sparse train route at the same observed phase and live pose"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-progress-route-splice-max-shift",
        type=float,
        default=0.15,
        help="maximum rigid train-route splice translation in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-progress-splice-contact-loss-fallback",
        action="store_true",
        help=(
            "restart the current train route from approach when consecutive "
            "policy-visible progress estimates show a post-splice contact loss"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-progress-splice-contact-loss-threshold",
        type=float,
        default=0.12,
        help="minimum latched-minus-live progress margin indicating contact loss",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-progress-splice-contact-loss-window",
        type=int,
        default=4,
        help="consecutive visual observations required before regrasp fallback",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-visual-tangent-recovery",
        action="store_true",
        help=(
            "on one post-grasp visual stall, use live wrist RGB-D door normals "
            "for a bounded tangent pull without simulator state"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-visual-tangent-step",
        type=float,
        default=0.008,
        help="per-observation OpenFridge RGB-D tangent pull in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-visual-tangent-steps",
        type=int,
        default=24,
        help="maximum number of RGB-D tangent recovery actions",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-visual-tangent-min-progress",
        type=float,
        default=0.50,
        help="minimum latched visual progress before tangent recovery",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-rank2-fallback",
        action="store_true",
        help=(
            "after the primary OpenFridge route and optional stage recovery "
            "remain incomplete, reset and try the third-ranked train route once; "
            "disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-rank5-fallback",
        action="store_true",
        help=(
            "after the third-ranked OpenFridge recovery remains unfinished, "
            "retry once with the sixth-ranked initial-observation train route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-rank5-near-tie-margin",
        type=float,
        default=0.0,
        help=(
            "start OpenFridge from rank 5 only when its initial-observation "
            "distance is within this margin of rank 0; zero disables the gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-base-only-route-indices",
        nargs="*",
        type=int,
        default=(),
        help="train-route regions that skip multi-stage OpenFridge fallbacks",
    )
    parser.add_argument(
        "--trajectory-route-open-fridge-rank4-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help="train-route regions that start from the fifth OpenFridge expert",
    )
    parser.add_argument(
        "--trajectory-route-toilet-rank1-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "train-only nearest-route regions eligible for the second ToiletSeatUp "
            "expert"
        ),
    )
    parser.add_argument(
        "--trajectory-route-toilet-rank1-max-retrieval-distance",
        type=float,
        default=0.0,
        help=(
            "maximum initial RGB retrieval distance for the task-local ToiletSeatUp "
            "rank-1 gate; zero disables the gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-close-microwave-rank2-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "train-only nearest-route regions that start from the third "
            "CloseMicrowave expert"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-rank2-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "train-only nearest-route regions that start OpenMicrowave from the "
            "third retrieval candidate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-unplug-rank1-initial-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "train-only nearest-route regions that start UnplugCharger from the "
            "second retrieval candidate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-alignment",
        action="store_true",
        help=(
            "align the selected microwave route from a reached local wrist "
            "RGB-D pregrasp; disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-max-shift",
        type=float,
        default=0.08,
        help="OOD gate for the local open-microwave correction in metres",
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-original-route-retry",
        action="store_true",
        help=(
            "after a bounded unsuccessful aligned terminal dwell, open and "
            "replay the selected original train route once; disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-outcome-diagnostics",
        action="store_true",
        help=(
            "record action-identical wrist RGB-D handle-motion metrics around "
            "microwave grasp, retry, and terminal phases; disabled by default"
        ),
    )
    parser.add_argument(
        "--trajectory-route-open-microwave-rank2-fallback",
        action="store_true",
        help=(
            "after aligned and original-route attempts both remain unfinished, "
            "retry once with the third-ranked initial-observation train route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-endpoint-delta",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help="train-heldout-tuned metric correction for plug insertion endpoint",
    )
    parser.add_argument(
        "--trajectory-route-plug-endpoint-rpy-delta",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("ROLL", "PITCH", "YAW"),
        help="train-heldout-tuned local endpoint rotation correction in radians",
    )
    parser.add_argument(
        "--trajectory-route-plug-endpoint-robust-residual",
        action="store_true",
        help=(
            "fit the Plug endpoint as a train-only Huber robust residual from "
            "the policy-visible socket centre"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-endpoint-socket-only",
        action="store_true",
        help=(
            "exclude loose-charger geometry from the train-only terminal XYZ "
            "regression while retaining it for grasp and orientation"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-front-keypoint",
        type=Path,
        default=None,
        help=(
            "optional train-only tiny RGB-D keypoint checkpoint for the Plug "
            "terminal XYZ expert"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-front-keypoint-max-correction",
        type=float,
        default=0.10,
        help=(
            "maximum accepted terminal XYZ correction from the train-only "
            "Plug keypoint expert; larger corrections fall back to baseline"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-front-keypoint-scale",
        type=float,
        default=1.0,
        help=(
            "trust-region scale applied to an accepted Plug keypoint terminal "
            "correction; one applies the full learned residual"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-endpoint-correction",
        type=Path,
        default=None,
        help=(
            "optional train-only dual-view RGB-D checkpoint for a bounded "
            "late Plug endpoint residual"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo",
        type=Path,
        default=None,
        help=(
            "optional train-only dual-view RGB-D checkpoint that predicts "
            "remaining terminal motion and visually gates two-prong contact"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-gate",
        type=Path,
        default=None,
        help=(
            "optional separately trained contact-acquisition expert; its "
            "geometry and contact heads gate the release-pose servo"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-gate",
        type=Path,
        default=None,
        help=(
            "optional train-only hard-negative expert used only to verify "
            "two-prong contact at release; acquisition remains isolated"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-spatial-geometry",
        type=Path,
        default=None,
        help=(
            "optional train-only dual-view spatial keypoint checkpoint that "
            "predicts the remaining Plug hole-to-prong SE(3) residual"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-post-contact-spatial-geometry",
        type=Path,
        default=None,
        help=(
            "optional contact-balanced spatial geometry checkpoint activated "
            "only after the learned two-contact acquisition event"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-max-step",
        type=float,
        default=0.012,
        help=(
            "maximum Cartesian correction in metres per learned Plug contact-"
            "servo step"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-max-rotation",
        type=float,
        default=0.0,
        help=(
            "maximum learned terminal orientation correction per step in "
            "radians; zero disables the SE(3) rotation branch"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-rotation-deadband",
        type=float,
        default=0.0,
        help=(
            "suppress learned rotation commands below this predicted "
            "angular residual in radians; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-max-total",
        type=float,
        default=0.012,
        help=(
            "maximum Cartesian deviation in metres from the accepted route "
            "endpoint across recurrent Plug contact-servo steps"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-threshold",
        type=float,
        default=0.55,
        help="per-prong contact probability required before release",
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-threshold",
        type=float,
        default=-1.0,
        help=(
            "per-prong probability for the isolated release gate; a negative "
            "value reuses the acquisition threshold"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-max-steps",
        type=int,
        default=12,
        help="maximum learned terminal correction steps before safe fallback",
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-geometry-weight",
        type=float,
        default=0.0,
        help=(
            "blend weight for the explicit visual prong-to-socket geometry "
            "residual versus the learned route-final motion"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-geometry-weight",
        type=float,
        default=-1.0,
        help=(
            "geometry-expert blend after learned contact acquisition; -1 "
            "keeps the pre-contact blend"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-translation-rotation-gate",
        type=float,
        default=0.0,
        help=(
            "temporarily suppress learned translation while the predicted "
            "angular residual exceeds this many radians; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-alternate",
        type=Path,
        default=None,
        help="optional second learned Plug servo selected by route distance",
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-alternate-max-retrieval-distance",
        type=float,
        default=-1.0,
        help=(
            "use the alternate learned Plug servo when the frozen route "
            "retrieval distance is at or below this value; negative disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-geometry-min",
        type=float,
        default=0.0,
        help="minimum predicted prong-to-socket residual norm for visual release",
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-geometry-max",
        type=float,
        default=0.0,
        help=(
            "maximum predicted prong-to-socket residual norm for visual release; "
            "zero disables the upper bound"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-contact-confirm-steps",
        type=int,
        default=1,
        help="consecutive learned contact-and-geometry confirmations before release",
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-min-steps",
        type=int,
        default=0,
        help=(
            "minimum closed-loop control steps after first learned contact "
            "acquisition before release can be confirmed"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-axial-step",
        type=float,
        default=0.0,
        help=(
            "train-calibrated axial seating motion per distinct post-contact "
            "frame; zero disables the isolated seating phase"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-axial-budget",
        type=float,
        default=0.0,
        help=(
            "maximum cumulative demonstrated-axis seating motion after first "
            "visual dual contact"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-direction",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.0),
        metavar=("DX", "DY", "DZ"),
        help=(
            "train-derived world-frame seating direction; the zero vector "
            "falls back to the retrieved demonstration tangent"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-post-contact-latched-geometry",
        action="store_true",
        help=(
            "lock the train-supervised spatial residual at first visual "
            "contact and execute it once instead of recurrently re-predicting"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-geometry-target",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
        help=(
            "train-only median successful-contact residual in world metres; "
            "the geometry head corrects toward this non-zero prototype"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-prototype-max-error",
        type=float,
        default=0.0,
        help=(
            "maximum predicted residual-to-contact-prototype error before "
            "release; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-motion-max",
        type=float,
        default=0.0,
        help=(
            "maximum predicted remaining translation to the train-supervised "
            "successful release pose; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-rotation-max",
        type=float,
        default=0.0,
        help=(
            "maximum predicted remaining rotation to the train-supervised "
            "successful release pose in radians; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-relief",
        type=float,
        default=0.0,
        help=(
            "move this many metres opposite the observed insertion axis "
            "before opening after confirmed contact; zero disables"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-advance",
        type=float,
        default=0.0,
        help=(
            "move this many metres along the learned route insertion axis "
            "immediately before opening the Plug gripper"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-project-motion-to-endpoint-axis",
        action="store_true",
        help=(
            "project the learned terminal translation onto the current "
            "route-to-endpoint axis to suppress contact-breaking lateral drift"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-project-motion-to-route-axis",
        action="store_true",
        help=(
            "project learned terminal motion onto the final train-route "
            "tangent, a stable latent insertion axis near the endpoint"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-require-contact-acquisition",
        action="store_true",
        help=(
            "keep the accepted route unchanged until the learned dual-contact "
            "event first activates the terminal insertion expert"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-on-confirm",
        action="store_true",
        help=(
            "release at the observed pose immediately after the learned "
            "dual-contact event passes its temporal and geometry gates"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-servo-release-on-geometry-only",
        action="store_true",
        help=(
            "use consecutive spatial-geometry convergence as the Plug "
            "release event without the legacy contact classifier"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-extension",
        type=float,
        default=0.0,
        help=(
            "extend the plug endpoint along the selected train trajectory's "
            "insertion axis; zero disables the bounded extension"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-insertion-dwell-steps",
        type=int,
        default=4,
        help="closed-gripper settling steps at the predicted plug endpoint",
    )
    parser.add_argument(
        "--trajectory-route-plug-insertion-position-threshold",
        type=float,
        default=0.008,
        help=(
            "maximum Cartesian endpoint error in metres before counting a "
            "closed-gripper plug settling step"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-insertion-wiggle",
        type=float,
        default=0.0,
        help=(
            "bounded lateral seating oscillation during the closed-gripper "
            "PlugCharger insertion dwell"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-insertion-wiggle-2d",
        action="store_true",
        help=(
            "scan both orthogonal socket-face axes during the bounded "
            "closed-gripper PlugCharger insertion dwell"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-contact-margin-route-indices",
        nargs="*",
        type=int,
        default=(),
        help=(
            "optional train-only route indices that activate plug terminal "
            "extension and longer insertion settling"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-zero-residual-retry",
        action="store_true",
        help=(
            "retry the same bounded insertion endpoint once before lateral "
            "search when its observation-routed contact margin is active"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-route-rank",
        type=int,
        default=-1,
        help="diagnostic rank in the broad observation-routed plug candidate list",
    )
    parser.add_argument(
        "--trajectory-route-plug-low-distance-rank1-threshold",
        type=float,
        default=0.0,
        help=(
            "use the second-ranked broad plug route only when the default "
            "initial-observation retrieval distance is at or below this value; "
            "zero disables the sparse gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-unplug-low-distance-rank3-threshold",
        type=float,
        default=0.0,
        help=(
            "use the fourth-ranked unplug route only when the visible charger "
            "geometry distance is at or below this value; zero disables the gate"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-pregrasp-tracking",
        action="store_true",
        help="enable experimental one-shot wrist RGB-D grasp-point tracking",
    )
    parser.add_argument(
        "--trajectory-route-plug-carry-presence-regrasp",
        action="store_true",
        help=(
            "retry one plug grasp only after two affirmative RGB-D observations "
            "that the charger remained on the table during early/mid carry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-grasp-ridge",
        type=Path,
        default=None,
        help=(
            "train-only 33-parameter object-centred Plug grasp adapter; "
            "falls back to the selected route when RGB-D geometry is unavailable"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-grasp-yaw-adapter",
        type=Path,
        default=None,
        help=(
            "train-only symmetry-aware Plug grasp-yaw adapter; applies only "
            "when its visual yaw disagrees strongly with the retrieved route"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-rgbd-diagnostics",
        action="store_true",
        help="log action-neutral terminal plug/socket RGB-D ROI metrics",
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-visual-servo",
        action="store_true",
        help=(
            "align the held Plug to its initially observed socket using the "
            "matched train route's successful terminal RGB-D geometry"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-fixed-release",
        action="store_true",
        help=(
            "hold the first visually aligned Plug release pose fixed while "
            "the gripper-open command settles instead of accumulating pushes"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-orientation-servo",
        action="store_true",
        help=(
            "match the held Plug's wrist-RGB-D principal frame to the selected "
            "train route before release"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-frozen-orientation-servo",
        action="store_true",
        help=(
            "estimate a robust Plug-frame correction once from five wrist "
            "RGB-D observations and freeze the bounded orientation target"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-frozen-object-pose-servo",
        action="store_true",
        help=(
            "freeze both the held Plug centre and principal frame from five "
            "wrist RGB-D observations for a stable coupled SE(3) target"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-max-total",
        type=float,
        default=0.015,
        help="maximum terminal visual-servo translation offset in metres",
    )
    parser.add_argument(
        "--trajectory-route-plug-terminal-postalign-push",
        action="store_true",
        help=(
            "after stable visual alignment, advance a bounded 6 mm over six "
            "closed-gripper steps along the train-route insertion direction"
        ),
    )
    parser.add_argument(
        "--trajectory-route-plug-insertion-search",
        action="store_true",
        help=(
            "enable observation-driven closed-gripper retract/reinsert search "
            "after a physically blocked plug endpoint"
        ),
    )
    parser.add_argument("--contact-recovery-calibration", type=Path, default=None)
    parser.add_argument("--contact-recovery-tasks", nargs="*", default=[])
    parser.add_argument("--contact-recovery-window", type=int, default=12)
    parser.add_argument("--contact-recovery-threshold", type=float, default=0.008)
    parser.add_argument("--contact-recovery-min-step", type=int, default=40)
    parser.add_argument("--contact-recovery-horizon", type=int, default=4)
    parser.add_argument("--contact-recovery-cooldown", type=int, default=20)
    parser.add_argument("--contact-recovery-weight", type=float, default=1.0)
    parser.add_argument("--contact-recovery-max-distance", type=float, default=0.08)
    parser.add_argument("--contact-recovery-max-step", type=float, default=0.04)
    parser.add_argument("--contact-recovery-neighbors", type=int, default=8)
    parser.add_argument("--contact-recovery-orientation-weight", type=float, default=0.04)
    parser.add_argument("--contact-recovery-use-expert-gripper", action="store_true")
    parser.add_argument("--contact-recovery-progress-slack", type=float, default=0.02)
    parser.add_argument("--visual-recovery-calibration", type=Path, default=None)
    parser.add_argument("--visual-recovery-tasks", nargs="*", default=[])
    parser.add_argument("--visual-recovery-window", type=int, default=12)
    parser.add_argument("--visual-recovery-threshold", type=float, default=0.008)
    parser.add_argument("--visual-recovery-min-step", type=int, default=40)
    parser.add_argument("--visual-recovery-horizon", type=int, default=32)
    parser.add_argument("--visual-recovery-cooldown", type=int, default=20)
    parser.add_argument("--visual-recovery-weight", type=float, default=1.0)
    parser.add_argument("--visual-recovery-max-distance", type=float, default=0.08)
    parser.add_argument("--visual-recovery-max-step", type=float, default=0.04)
    parser.add_argument("--visual-recovery-neighbors", type=int, default=8)
    parser.add_argument("--visual-recovery-pose-candidates", type=int, default=256)
    parser.add_argument("--visual-recovery-orientation-weight", type=float, default=0.04)
    parser.add_argument(
        "--visual-recovery-visual-weight", type=float, default=-1.0,
        help="negative uses the train-only leave-one-episode-out selected task weight",
    )
    parser.add_argument("--visual-recovery-progress-slack", type=float, default=0.02)
    parser.add_argument("--visual-recovery-use-expert-gripper", action="store_true")
    parser.add_argument("--reach-target-calibration", type=Path, default=None)
    parser.add_argument("--reach-target-servo-weight", type=float, default=0.0)
    parser.add_argument("--reach-target-max-step", type=float, default=0.04)
    args = parser.parse_args()
    if args.gripper_close_hold_steps < 0:
        parser.error("--gripper-close-hold-steps must be nonnegative")
    if args.point_route_diagnostic_interval < 0:
        parser.error("--point-route-diagnostic-interval must be nonnegative")
    if not 0 <= args.point_route_close_distance_m <= 0.1:
        parser.error("--point-route-close-distance-m must be in [0, 0.1]")
    if args.point_route_grid_size_override not in {0, 16, 24, 32}:
        parser.error("--point-route-grid-size-override must be 0, 16, 24, or 32")
    if not 0 <= args.point_route_world_scale <= 1:
        parser.error("--point-route-world-scale must be in [0, 1]")
    return args


def main() -> None:
    args = parse_args()
    eval_root = args.rlbench_root.resolve() / "controlvla_eval"
    sys.path.insert(0, str(eval_root))
    import protocol
    import rlbench_action_adapter

    policy = Policy(args, rlbench_action_adapter)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port)); server.listen(1)
    print(f"[eiwam-rlbench] serving official 8-D actions on {args.host}:{args.port}", flush=True)
    while True:
        connection, _ = server.accept()
        try:
            while True:
                try:
                    message, images = protocol.recv_message(connection)
                except ConnectionError:
                    break
                try:
                    command = message.get("cmd")
                    if command == "ping":
                        response = {"ok": True, "action_dim": 8, "latent_action_dim": 7}
                    elif command == "reset":
                        policy.reset(str(message.get("task_name", "")), message.get("seed"))
                        response = {"ok": True}
                    elif command == "act":
                        response = {"ok": True, **policy.act(message, images)}
                    else:
                        response = {"ok": False, "error": f"unknown command: {command}"}
                except Exception as error:
                    response = {"ok": False, "error": f"{type(error).__name__}: {error}"}
                protocol.send_message(connection, response)
        finally:
            connection.close()


if __name__ == "__main__":
    main()
