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
from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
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
    red_reach_target_centroid,
)
from sparseroute_wam.models.toilet_grasp_ridge import ToiletGraspRidge
from sparseroute_wam.models.open_fridge_grasp_ridge import OpenFridgeGraspRidge
from train_eiwam_arx5 import build_backbone, file_sha256, load_torch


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
            spatial_encoder_kind=str(
                checkpoint["ei_config"].get("spatial_encoder_kind", "flat")
            ),
            task_action_rank=int(checkpoint["ei_config"].get("task_action_rank", 0)),
        ).to(self.device)
        self.model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
        self.model.eval()
        self.tasks = tuple(checkpoint["tasks"])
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
                ).to(self.device)
                self.point_route_grid_size = int(keypose["point_grid_size"])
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
        if args.trajectory_route_observation_progress_event_release_after < 1:
            raise ValueError(
                "trajectory-route observation progress event-release window must be positive"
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
            (
                "event release",
                args.trajectory_route_observation_progress_event_release_tasks,
            ),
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
        self.toilet_grasp_ridge = None
        if args.trajectory_route_toilet_grasp_ridge is not None:
            if "toilet_seat_up" not in self.trajectory_route_tasks:
                raise ValueError("toilet grasp ridge requires the ToiletSeatUp trajectory route")
            if not 0.0 < args.trajectory_route_toilet_grasp_ridge_max_shift <= 0.10:
                raise ValueError("toilet grasp ridge maximum shift must be in (0, 0.10]")
            self.toilet_grasp_ridge = ToiletGraspRidge(
                args.trajectory_route_toilet_grasp_ridge
            )
        self.open_fridge_grasp_ridge = None
        if args.trajectory_route_open_fridge_grasp_ridge is not None:
            if "open_fridge" not in self.trajectory_route_tasks:
                raise ValueError(
                    "OpenFridge grasp ridge requires the OpenFridge trajectory route"
                )
            if not 0.0 < args.trajectory_route_open_fridge_grasp_ridge_max_shift <= 0.10:
                raise ValueError(
                    "OpenFridge grasp ridge maximum shift must be in (0, 0.10]"
                )
            if not 0.0 <= args.trajectory_route_open_fridge_grasp_ridge_max_apply_norm <= 0.10:
                raise ValueError(
                    "OpenFridge grasp ridge maximum apply norm must be in [0, 0.10]"
                )
            self.open_fridge_grasp_ridge = OpenFridgeGraspRidge(
                args.trajectory_route_open_fridge_grasp_ridge
            )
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
                plug_terminal_rgbd_diagnostics=getattr(
                    args, "trajectory_route_plug_terminal_rgbd_diagnostics", False
                ),
                plug_insertion_search=args.trajectory_route_plug_insertion_search,
                terminal_rewind_after=args.trajectory_route_terminal_rewind_after,
                route_rank=args.trajectory_route_rank,
                alternate_route_after=args.trajectory_route_alternate_after,
                max_route_candidates=args.trajectory_route_max_candidates,
                terminal_extension_m=args.trajectory_route_terminal_extension,
                contact_dwells=args.trajectory_route_contact_dwells,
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
                put_scene_route_alignment=(
                    args.trajectory_route_put_scene_route_alignment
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
                slide_low_distance_rank2_threshold=getattr(
                    args,
                    "trajectory_route_slide_low_distance_rank2_threshold",
                    0.0,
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
                slide_preclose_reach_gate_m=(
                    args.trajectory_route_slide_preclose_reach_gate
                ),
                slide_pull_extension_m=args.trajectory_route_slide_pull_extension,
                slide_outcome_diagnostics=(
                    args.trajectory_route_slide_outcome_diagnostics
                ),
                slide_observed_pull_completion=(
                    args.trajectory_route_slide_observed_pull_completion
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
                open_fridge_max_shift_m=(
                    args.trajectory_route_open_fridge_max_shift
                ),
                open_fridge_orientation_yaw_cap_rad=(
                    args.trajectory_route_open_fridge_orientation_yaw_cap
                ),
                open_fridge_stage_recovery=(
                    args.trajectory_route_open_fridge_stage_recovery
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
                close_microwave_rank2_initial_route_indices=tuple(
                    args.trajectory_route_close_microwave_rank2_initial_route_indices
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
        self.frame_interval = int(manifest["temporal_contract"]["frame_interval"])
        if self.frame_interval < 1:
            raise ValueError("RLBench frame interval must be positive")
        self.raw_context_frames = (self.context_frames - 1) * self.frame_interval + 1
        self.spatial_grid_size = int(checkpoint["ei_config"].get("spatial_grid_size", 0))
        self.front: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.wrist: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.states: deque[np.ndarray] = deque(maxlen=self.raw_context_frames)
        self.initial_front: np.ndarray | None = None
        self.initial_wrist: np.ndarray | None = None
        self.initial_state: np.ndarray | None = None
        self.task_index: int | None = None
        self.task_name: str | None = None
        self.current_seed: int | None = None
        self.chunk: np.ndarray | None = None
        self.chunk_index = 0
        self.grounded_target_xyz: np.ndarray | None = None
        self.gripper_latched_closed = False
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
        self.trajectory_route_observation_progress_best_value = None
        self.trajectory_route_observation_progress_stall_count = 0
        self.trajectory_route_observation_progress_last_cursor = None
        self.trajectory_route_observation_progress_cursor_stall_count = 0
        self.trajectory_route_visual_outcome_value = None
        self.trajectory_route_visual_outcome_incomplete_count = 0
        self.trajectory_route_visual_outcome_trigger_count = 0
        self.keypose_chunk_active = False
        self.last_valid_ee_pose: np.ndarray | None = None
        self.invalid_ee_pose_streak = 0
        self.invalid_action_streak = 0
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
        self.current_seed = None if seed is None else int(seed)
        if seed is not None:
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        self.front.clear(); self.wrist.clear(); self.states.clear()
        self.initial_front = None; self.initial_wrist = None; self.initial_state = None
        self.chunk = None; self.chunk_index = 0
        self.grounded_target_xyz = None
        self.gripper_latched_closed = False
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
        self.trajectory_route_observation_progress_best_value = None
        self.trajectory_route_observation_progress_stall_count = 0
        self.trajectory_route_observation_progress_last_cursor = None
        self.trajectory_route_observation_progress_cursor_stall_count = 0
        self.trajectory_route_visual_outcome_value = None
        self.trajectory_route_visual_outcome_incomplete_count = 0
        self.trajectory_route_visual_outcome_trigger_count = 0
        self.keypose_chunk_active = False
        self.last_valid_ee_pose = None
        self.invalid_ee_pose_streak = 0
        self.invalid_action_streak = 0
        if self.trajectory_route is not None:
            self.trajectory_route.reset()

    def _image(self, image: np.ndarray) -> np.ndarray:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        return np.asarray(
            Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
                (self.image_size, self.image_size), resampling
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
        return torch.from_numpy(array.copy()).permute(0, 3, 1, 2).float().div(127.5).sub(1.0).unsqueeze(0).to(self.device)

    def _tensor_spatial(self) -> torch.Tensor:
        if self.spatial_grid_size <= 0:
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
                        (self.spatial_grid_size, self.spatial_grid_size), resampling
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
        )
        if (
            (progress_stall_recovery or cursor_stall_recovery)
            and route._activate_next_generic_route()
        ):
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
        candidate = stabilize_observation_progress_anchor(
            previous_cursor, candidate, forward_only
        )
        transition_floor = max(0, min(previous_cursor, candidate) - slack)
        release_blocked_event = (
            self.task_name
            in self.args.trajectory_route_observation_progress_event_release_tasks
            and self.trajectory_route_observation_progress_cursor_stall_count
            >= self.args.trajectory_route_observation_progress_event_release_after
        )
        for transition in transitions:
            transition = int(transition)
            if transition < transition_floor:
                continue
            if transition > candidate + int(self.args.trajectory_route_lookahead):
                break
            if float(gripper_route[transition] >= 0.5) != live_state:
                if release_blocked_event:
                    # The learned visual phase can legitimately remain static
                    # until a discrete close/open event changes the scene.  If
                    # the route cursor has consequently stalled, allow exactly
                    # the pending demonstrated event to become reachable; the
                    # observed gripper transition clears the mismatch on the
                    # following request and normal visual anchoring resumes.
                    candidate = max(
                        candidate,
                        max(
                            0,
                            transition
                            - int(self.args.trajectory_route_lookahead),
                        ),
                    )
                    print(
                        "[eiwam-rlbench] observation-progress released blocked "
                        f"gripper event task={self.task_name} "
                        f"policy_step={self.policy_step} transition={transition} "
                        f"cursor={previous_cursor}->{candidate}",
                        flush=True,
                    )
                    break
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
            if (
                self.task_name == "toilet_seat_up"
                and self.toilet_grasp_ridge is not None
                and images.get("front_points") is not None
            ):
                predicted_grasp = self.toilet_grasp_ridge.predict(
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
                predicted_grasp = self.open_fridge_grasp_ridge.predict(
                    images["focus"], images["front_points"]
                )
                route_grasp = (
                    selected.ee_pose[selected.alignment_index, :3]
                    + selected.translation_offset
                )
                correction = self.open_fridge_grasp_ridge.fusion * (
                    predicted_grasp - route_grasp
                )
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
                    f"fusion={self.open_fridge_grasp_ridge.fusion:.2f} "
                    f"raw_xy_norm={correction_norm:.6f} "
                    f"applied={alignment_applied} correction={correction.tolist()}",
                    flush=True,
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
        latent = self.action_adapter.absolute_action_to_latent(target, ee_pose)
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
        latent[6] = target[7]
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
            and self.task_name in self.keypose_route_tasks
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
            self.task_name in self.keypose_route_tasks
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
                    output_tensor = self.keypose_route(
                        torch.from_numpy(point_features).unsqueeze(0).to(self.device),
                        torch.from_numpy(raw_state).unsqueeze(0).to(self.device),
                        batch["task_index"],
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
                prediction[:, 6] = (
                    1.0 / (1.0 + np.exp(-np.clip(prediction[:, 6], -30.0, 30.0))) >= 0.5
                ).astype(np.float32)
                self.keypose_chunk_active = False
            self.chunk = prediction
            self.chunk_index = 0
        latent = self.chunk[self.chunk_index].copy()
        self.chunk_index += 1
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
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12710)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--chunk-exec-steps", type=int, default=1)
    parser.add_argument("--translation-gain", type=float, default=1.0)
    parser.add_argument("--rotation-gain", type=float, default=1.0)
    parser.add_argument("--position-only-tasks", nargs="*", default=[])
    parser.add_argument("--gripper-latch-tasks", nargs="*", default=[])
    parser.add_argument("--correction-gate-tasks", nargs="*", default=[])
    parser.add_argument("--correction-gate-window", type=int, default=12)
    parser.add_argument("--correction-gate-threshold", type=float, default=0.008)
    parser.add_argument("--correction-gate-min-step", type=int, default=40)
    parser.add_argument("--correction-gate-horizon", type=int, default=32)
    parser.add_argument("--correction-gate-cooldown", type=int, default=20)
    parser.add_argument("--correction-gate-scale", type=float, default=1.0)
    parser.add_argument("--correction-gate-after-contact-recovery", action="store_true")
    parser.add_argument("--keypose-route-checkpoint", type=Path, default=None)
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
        "--trajectory-route-toilet-grasp-ridge",
        type=Path,
        default=None,
        help="train-only RGB-D ridge artifact for bounded ToiletSeatUp route alignment",
    )
    parser.add_argument(
        "--trajectory-route-toilet-grasp-ridge-max-shift",
        type=float,
        default=0.05,
        help="maximum XY correction applied by the ToiletSeatUp ridge in metres",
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
        "--trajectory-route-observation-progress-event-release-tasks",
        nargs="*",
        default=[],
        help=(
            "task subset allowed to execute a pending demonstrated gripper "
            "event after the observation-anchored cursor remains stagnant"
        ),
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-event-release-after",
        type=int,
        default=8,
        help="stagnant cursor observations required before releasing a pending event",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-stall-recovery-tasks",
        nargs="*",
        default=[],
        help="optional task subset receiving learned-progress stall recovery",
    )
    parser.add_argument(
        "--trajectory-route-observation-progress-cursor-stall-recovery-tasks",
        nargs="*",
        default=[],
        help="optional task subset receiving cursor-stall route recovery",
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
        "--trajectory-route-terminal-extension",
        type=float,
        default=0.0,
        help="extend the final train-trajectory motion direction by this many metres",
    )
    parser.add_argument(
        "--trajectory-route-contact-dwells",
        action="store_true",
        help="hold generic grasp and release contact poses until observed execution",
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
        "--trajectory-route-put-scene-route-alignment",
        action="store_true",
        help=(
            "route PutUmbrella by train-only RGB-D umbrella-to-stand relative "
            "geometry before rigid grasp alignment"
        ),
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
        "--trajectory-route-plug-terminal-rgbd-diagnostics",
        action="store_true",
        help="log action-neutral terminal plug/socket RGB-D ROI metrics",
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
    return parser.parse_args()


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
