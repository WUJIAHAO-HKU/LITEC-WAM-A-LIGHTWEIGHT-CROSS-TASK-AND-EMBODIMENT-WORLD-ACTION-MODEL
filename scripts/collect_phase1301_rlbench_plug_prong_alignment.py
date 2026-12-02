#!/usr/bin/env python3
"""Collect train-only dual-prong alignment supervision for RLBench Plug.

Privileged simulator geometry is used only to form training labels.  Runtime
inputs stored beside the labels are front/wrist RGB-D and the observed EE pose.
No selection, gate, official-validation, or sealed-test episode is accepted.
"""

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


def canonical_action(pose: np.ndarray, gripper: float) -> np.ndarray:
    pose = np.asarray(pose, np.float32).reshape(7).copy()
    pose[3:7] /= max(float(np.linalg.norm(pose[3:7])), 1e-8)
    return np.concatenate((pose, [float(gripper >= 0.5)])).astype(np.float32)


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--episode-start", type=int, required=True)
    parser.add_argument("--episode-end", type=int, required=True)
    parser.add_argument("--terminal-frames", type=int, default=28)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.episode_start <= args.episode_end <= 63:
        raise ValueError("collector is restricted to train episodes 0--63")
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
    sensor1, sensor2 = ProximitySensor("sensor1"), ProximitySensor("sensor2")
    detector1, detector2 = Shape("detector1"), Shape("detector2")
    rows = []
    try:
        for episode_index in requested:
            record = records[episode_index]
            if int(record["seed"]) != 730000 + episode_index:
                raise ValueError("unexpected train-seed contract")
            episode_path = converted_root / record["relative_path"]
            poses = np.load(episode_path / "ee_pose.npy", mmap_mode="r")
            qpos = np.load(episode_path / "qpos.npy", mmap_mode="r")
            length = min(len(poses), len(qpos))
            gripper = np.asarray(qpos[:length, -1] >= 0.5, np.int8)
            release = np.flatnonzero((gripper[:-1] == 0) & (gripper[1:] == 1)) + 1
            if release.size != 1:
                raise RuntimeError(f"episode {episode_index} has {len(release)} releases")
            release_index = int(release[0])
            first_sample = max(1, release_index - args.terminal_frames)

            random.seed(int(record["seed"]))
            np.random.seed(int(record["seed"]))
            _, observation = task.reset()
            samples = {name: [] for name in (
                "front_rgb", "wrist_rgb", "front_point_cloud", "wrist_point_cloud",
                "ee_pose", "route_final_ee_pose", "prong_positions",
                "hole_positions", "center_residual", "pair_rotation_vector",
                "detected", "source_frame", "frames_to_release",
            )}
            error = None
            success = False
            for frame in range(1, length):
                action = canonical_action(poses[frame], qpos[frame, -1])
                try:
                    observation, reward, terminated = task.step(action)
                except Exception as exc:  # preserve exact infrastructure evidence
                    error = f"{type(exc).__name__}: {exc}"
                    break
                if first_sample <= frame <= release_index:
                    prongs = np.asarray(
                        [detector1.get_position(), detector2.get_position()], np.float32
                    )
                    holes = np.asarray(
                        [sensor1.get_position(), sensor2.get_position()], np.float32
                    )
                    samples["front_rgb"].append(np.asarray(observation.front_rgb, np.uint8))
                    samples["wrist_rgb"].append(np.asarray(observation.wrist_rgb, np.uint8))
                    samples["front_point_cloud"].append(
                        np.asarray(observation.front_point_cloud, np.float32)
                    )
                    samples["wrist_point_cloud"].append(
                        np.asarray(observation.wrist_point_cloud, np.float32)
                    )
                    samples["ee_pose"].append(
                        np.asarray(observation.gripper_pose, np.float32)
                    )
                    samples["route_final_ee_pose"].append(
                        np.asarray(poses[release_index], np.float32)
                    )
                    samples["prong_positions"].append(prongs)
                    samples["hole_positions"].append(holes)
                    samples["center_residual"].append(
                        holes.mean(0) - prongs.mean(0)
                    )
                    samples["pair_rotation_vector"].append(
                        rotation_vector_between(prongs[1] - prongs[0], holes[1] - holes[0])
                    )
                    samples["detected"].append(
                        [sensor1.is_detected(detector1), sensor2.is_detected(detector2)]
                    )
                    samples["source_frame"].append(frame)
                    samples["frames_to_release"].append(release_index - frame)
                success = bool(reward > 0.0)
                if terminated:
                    break

            payload_path = args.out / f"episode_{episode_index:03d}.npz"
            payload = {
                key: np.asarray(value)
                for key, value in samples.items()
            }
            payload.update({
                "episode_index": np.asarray(episode_index, np.int64),
                "seed": np.asarray(int(record["seed"]), np.int64),
                "release_index": np.asarray(release_index, np.int64),
                "exact_replay_success": np.asarray(success),
            })
            with payload_path.open("wb") as handle:
                np.savez_compressed(handle, **payload)
            row = {
                "episode_index": episode_index,
                "seed": int(record["seed"]),
                "samples": len(samples["source_frame"]),
                "release_index": release_index,
                "exact_replay_success": success,
                "error": error,
                "file": payload_path.name,
                "sha256": sha256(payload_path),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        environment.shutdown()

    summary = {
        "schema": "sparseroute-wam.rlbench-plug-prong-alignment-train.v1",
        "task": TASK,
        "episode_indices": [args.episode_start, args.episode_end],
        "maximum_episode_index": 63,
        "samples": sum(row["samples"] for row in rows),
        "successful_exact_replays": sum(row["exact_replay_success"] for row in rows),
        "episodes": rows,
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
