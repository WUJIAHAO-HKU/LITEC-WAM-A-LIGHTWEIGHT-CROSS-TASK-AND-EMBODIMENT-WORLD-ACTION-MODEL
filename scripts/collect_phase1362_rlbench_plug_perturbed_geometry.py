#!/usr/bin/env python3
"""Collect train-only off-manifold Plug geometry under safe pose perturbations."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np


RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
sys.path[:0] = [str(RL_ROOT / "controlvla_eval"), str(RL_ROOT / "rlbench_upstream")]

from run_rlbench_eval import make_observation_config, task_class  # noqa: E402
from rlbench.action_modes.action_mode import MoveArmThenGripper  # noqa: E402
from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning  # noqa: E402
from rlbench.action_modes.gripper_action_modes import Discrete  # noqa: E402
from rlbench.environment import Environment  # noqa: E402
from pyrep.objects.shape import Shape  # noqa: E402
from pyrep.objects.proximity_sensor import ProximitySensor  # noqa: E402


TASK = "plug_charger_in_power_supply"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_action(pose: np.ndarray, gripper: float = 0.0) -> np.ndarray:
    value = np.asarray(pose, np.float32).reshape(7).copy()
    value[3:7] /= max(float(np.linalg.norm(value[3:7])), 1e-8)
    return np.concatenate((value, [float(gripper >= 0.5)])).astype(np.float32)


def rotation_vector_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    source /= max(float(np.linalg.norm(source)), 1e-12)
    target /= max(float(np.linalg.norm(target)), 1e-12)
    cross = np.cross(source, target)
    sine = float(np.linalg.norm(cross))
    cosine = float(np.clip(source @ target, -1.0, 1.0))
    if sine < 1e-10:
        return np.zeros(3, np.float32)
    return (cross / sine * np.arctan2(sine, cosine)).astype(np.float32)


def quaternion_multiply_xyzw(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lx, ly, lz, lw = np.asarray(left, np.float64)
    rx, ry, rz, rw = np.asarray(right, np.float64)
    value = np.asarray([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ], np.float64)
    value /= max(float(np.linalg.norm(value)), 1e-12)
    return value.astype(np.float32)


def insertion_axis_grid(
    poses: np.ndarray, release_index: int, samples_per_episode: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build train-derived axial/contact perturbations without task-state access.

    The demonstrated approach direction defines the axial basis.  The grid
    deliberately concentrates samples around the contact transition while
    retaining four small transverse offsets for alignment supervision.
    """
    reference_index = max(1, release_index - 20)
    axis = np.asarray(
        poses[release_index - 1, :3] - poses[reference_index, :3], np.float32
    )
    axis /= max(float(np.linalg.norm(axis)), 1e-8)
    helper = np.asarray([0.0, 0.0, 1.0], np.float32)
    if abs(float(axis @ helper)) > 0.9:
        helper = np.asarray([0.0, 1.0, 0.0], np.float32)
    transverse_a = np.cross(axis, helper)
    transverse_a /= max(float(np.linalg.norm(transverse_a)), 1e-8)
    transverse_b = np.cross(axis, transverse_a)
    transverse_b /= max(float(np.linalg.norm(transverse_b)), 1e-8)
    axial_offsets = (-0.018, -0.014, -0.010, -0.007, -0.004, -0.002, 0.0, 0.002)
    deltas = [axis * np.float32(offset) for offset in axial_offsets]
    deltas.extend([
        axis * np.float32(-0.005) + transverse_a * np.float32(0.003),
        axis * np.float32(-0.005) - transverse_a * np.float32(0.003),
        axis * np.float32(-0.005) + transverse_b * np.float32(0.003),
        axis * np.float32(-0.005) - transverse_b * np.float32(0.003),
    ])
    return deltas[:samples_per_episode], axis


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--episode-start", type=int, required=True)
    parser.add_argument("--episode-end", type=int, required=True)
    parser.add_argument("--samples-per-episode", type=int, default=5)
    parser.add_argument("--retreat-frames", type=int, default=10)
    parser.add_argument("--max-translation-m", type=float, default=0.025)
    parser.add_argument("--max-rotation-rad", type=float, default=0.0)
    parser.add_argument(
        "--sampling-mode",
        choices=("random_se3", "insertion_axis_grid"),
        default="random_se3",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.episode_start <= args.episode_end <= 63:
        raise ValueError("collector is restricted to train episodes 0--63")
    if not 1 <= args.samples_per_episode <= 12:
        raise ValueError("samples-per-episode must be in [1, 12]")
    if not 0.005 <= args.max_translation_m <= 0.04:
        raise ValueError("max-translation-m must be in [0.005, 0.04]")
    if not 0.0 <= args.max_rotation_rad <= 0.20:
        raise ValueError("max-rotation-rad must be in [0, 0.20]")
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    converted_root = Path(manifest["converted_root"])
    records = {
        int(row["episode_index"]): row
        for row in manifest["episodes"]
        if row["task"] == TASK and row["split"] == "train"
    }
    requested = list(range(args.episode_start, args.episode_end + 1))
    if any(index not in records for index in requested):
        raise ValueError("requested episode is absent from the train split")
    args.out.mkdir(parents=True, exist_ok=True)

    environment = Environment(
        MoveArmThenGripper(
            EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()
        ),
        obs_config=make_observation_config(64, True),
        headless=True,
    )
    environment.launch()
    task = environment.get_task(task_class(TASK))
    task.set_variation(0)
    charger = Shape("charger")
    detector1, detector2 = Shape("detector1"), Shape("detector2")
    sensor1, sensor2 = ProximitySensor("sensor1"), ProximitySensor("sensor2")
    rows = []
    try:
        for episode_index in requested:
            record = records[episode_index]
            episode_path = converted_root / record["relative_path"]
            poses = np.load(episode_path / "ee_pose.npy", mmap_mode="r")
            qpos = np.load(episode_path / "qpos.npy", mmap_mode="r")
            length = min(len(poses), len(qpos))
            gripper = np.asarray(qpos[:length, -1] >= 0.5, np.int8)
            releases = np.flatnonzero((gripper[:-1] == 0) & (gripper[1:] == 1)) + 1
            if releases.size != 1:
                raise RuntimeError(f"episode {episode_index} has {len(releases)} releases")
            release_index = int(releases[0])
            anchor_index = max(1, release_index - args.retreat_frames)
            random.seed(int(record["seed"]))
            np.random.seed(int(record["seed"]))
            _, observation = task.reset()
            error = None
            samples = {name: [] for name in (
                "front_rgb", "wrist_rgb", "front_point_cloud", "wrist_point_cloud",
                "ee_pose", "route_final_ee_pose", "prong_positions",
                "hole_positions", "center_residual", "pair_rotation_vector",
                "detected", "source_frame", "frames_to_release", "perturbation",
                "rotation_perturbation", "insertion_axis", "axial_perturbation_m",
            )}
            try:
                for frame in range(1, anchor_index + 1):
                    observation, _, _ = task.step(
                        canonical_action(poses[frame], qpos[frame, -1])
                    )
                grasped = task._task.robot.gripper.get_grasped_objects()
                if not any(obj.get_handle() == charger.get_handle() for obj in grasped):
                    raise RuntimeError("charger was not grasped at perturbation anchor")
                rng = np.random.default_rng(910000 + episode_index)
                base_pose = np.asarray(poses[release_index - 1], np.float32).copy()
                anchor_pose = np.asarray(poses[anchor_index], np.float32).copy()
                structured_deltas = None
                demonstrated_axis = np.zeros(3, np.float32)
                if args.sampling_mode == "insertion_axis_grid":
                    structured_deltas, demonstrated_axis = insertion_axis_grid(
                        poses, release_index, args.samples_per_episode
                    )
                for sample_index in range(args.samples_per_episode):
                    if sample_index:
                        observation, _, _ = task.step(canonical_action(anchor_pose, 0.0))
                    if structured_deltas is None:
                        direction = rng.normal(size=3).astype(np.float32)
                        direction /= max(float(np.linalg.norm(direction)), 1e-8)
                        radius = float(rng.uniform(0.004, args.max_translation_m))
                        delta = direction * radius
                    else:
                        delta = structured_deltas[sample_index]
                    target = base_pose.copy()
                    target[:3] += delta
                    rotation_axis = rng.normal(size=3).astype(np.float32)
                    rotation_axis /= max(
                        float(np.linalg.norm(rotation_axis)), 1e-8
                    )
                    rotation_angle = (
                        0.0 if structured_deltas is not None else float(
                            rng.uniform(-args.max_rotation_rad, args.max_rotation_rad)
                        )
                    )
                    half_angle = 0.5 * rotation_angle
                    delta_quaternion = np.concatenate((
                        rotation_axis * np.sin(half_angle),
                        [np.cos(half_angle)],
                    )).astype(np.float32)
                    target[3:7] = quaternion_multiply_xyzw(
                        delta_quaternion, target[3:7]
                    )
                    observation, _, _ = task.step(canonical_action(target, 0.0))
                    grasped = task._task.robot.gripper.get_grasped_objects()
                    if not any(obj.get_handle() == charger.get_handle() for obj in grasped):
                        break
                    prongs = np.asarray(
                        [detector1.get_position(), detector2.get_position()], np.float32
                    )
                    holes = np.asarray(
                        [sensor1.get_position(), sensor2.get_position()], np.float32
                    )
                    samples["front_rgb"].append(np.asarray(observation.front_rgb, np.uint8))
                    samples["wrist_rgb"].append(np.asarray(observation.wrist_rgb, np.uint8))
                    samples["front_point_cloud"].append(np.asarray(observation.front_point_cloud, np.float32))
                    samples["wrist_point_cloud"].append(np.asarray(observation.wrist_point_cloud, np.float32))
                    samples["ee_pose"].append(np.asarray(observation.gripper_pose, np.float32))
                    samples["route_final_ee_pose"].append(base_pose)
                    samples["prong_positions"].append(prongs)
                    samples["hole_positions"].append(holes)
                    samples["center_residual"].append(holes.mean(0) - prongs.mean(0))
                    samples["pair_rotation_vector"].append(
                        rotation_vector_between(prongs[1] - prongs[0], holes[1] - holes[0])
                    )
                    samples["detected"].append([
                        sensor1.is_detected(detector1), sensor2.is_detected(detector2)
                    ])
                    samples["source_frame"].append(sample_index)
                    samples["frames_to_release"].append(0)
                    samples["perturbation"].append(delta)
                    samples["rotation_perturbation"].append(
                        rotation_axis * rotation_angle
                    )
                    samples["insertion_axis"].append(demonstrated_axis)
                    samples["axial_perturbation_m"].append(
                        float(delta @ demonstrated_axis)
                        if structured_deltas is not None else np.nan
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            payload_path = args.out / f"episode_{episode_index:03d}.npz"
            payload = {key: np.asarray(value) for key, value in samples.items()}
            payload.update({
                "episode_index": np.asarray(episode_index, np.int64),
                "seed": np.asarray(int(record["seed"]), np.int64),
                "release_index": np.asarray(release_index, np.int64),
                "exact_replay_success": np.asarray(False),
                "perturbed_geometry": np.asarray(True),
            })
            with payload_path.open("wb") as handle:
                np.savez_compressed(handle, **payload)
            row = {
                "episode_index": episode_index,
                "seed": int(record["seed"]),
                "samples": len(samples["source_frame"]),
                "release_index": release_index,
                "error": error,
                "file": payload_path.name,
                "sha256": sha256(payload_path),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        environment.shutdown()

    summary = {
        "schema": "sparseroute-wam.rlbench-plug-perturbed-geometry-train.v1",
        "task": TASK,
        "episode_indices": [args.episode_start, args.episode_end],
        "maximum_episode_index": 63,
        "samples": sum(row["samples"] for row in rows),
        "episodes_with_samples": sum(row["samples"] > 0 for row in rows),
        "samples_per_episode": args.samples_per_episode,
        "retreat_frames": args.retreat_frames,
        "maximum_translation_m": args.max_translation_m,
        "maximum_rotation_rad": args.max_rotation_rad,
        "sampling_mode": args.sampling_mode,
        "runtime_inputs": [
            "front_rgb", "wrist_rgb", "front_point_cloud",
            "wrist_point_cloud", "ee_pose",
        ],
        "training_only_privileged_labels": [
            "prong_positions", "hole_positions", "center_residual",
            "pair_rotation_vector", "detected",
        ],
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "official_validation_used": False,
        "sealed_test_used": False,
        "policy_privileged_state_used": False,
    }
    temporary = args.out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary.replace(args.out / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
