#!/usr/bin/env python3
"""Collect train-only contact-recovery pairs for EI-WAM.

Each sample replays an official train demonstration up to a selected phase,
spawns a matched nominal/off-manifold pair, and labels the perturbed sample
with a return-to-route action before normal route execution resumes.  Matched
nominal negatives make the learned recovery confidence meaningful.
Validation and sealed-test seeds are rejected by construction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def observation_config(image_size: int):
    from rlbench.observation_config import ObservationConfig

    config = ObservationConfig()
    config.set_all(False)
    config.front_camera.rgb = True
    config.wrist_camera.rgb = True
    config.front_camera.image_size = [image_size, image_size]
    config.wrist_camera.image_size = [image_size, image_size]
    config.joint_positions = True
    config.gripper_open = True
    config.gripper_pose = True
    return config


def canonical_pose_action(pose: np.ndarray, gripper: float) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float32).reshape(-1).copy()
    if pose.size != 7:
        raise ValueError("expected an absolute 7-D EE pose")
    pose[3:7] /= max(float(np.linalg.norm(pose[3:7])), 1e-8)
    action = np.concatenate([pose, [float(gripper >= 0.5)]]).astype(np.float32)
    if not np.isfinite(action).all():
        raise ValueError("non-finite correction action")
    return action


def state_from_observation(observation) -> np.ndarray:
    pose = np.asarray(observation.gripper_pose, dtype=np.float32).reshape(-1)
    if pose.size != 7:
        raise ValueError("RLBench observation is missing gripper_pose")
    return np.concatenate(
        [pose, [float(observation.gripper_open >= 0.5)]]
    ).astype(np.float32)


def append_observation(history: dict[str, deque], observation) -> None:
    history["front"].append(np.asarray(observation.front_rgb, dtype=np.uint8).copy())
    history["wrist"].append(np.asarray(observation.wrist_rgb, dtype=np.uint8).copy())
    history["state"].append(state_from_observation(observation))
    while len(history["front"]) < history["front"].maxlen:
        history["front"].appendleft(history["front"][0].copy())
        history["wrist"].appendleft(history["wrist"][0].copy())
        history["state"].appendleft(history["state"][0].copy())


def model_context(
    history: dict[str, deque],
    frame_interval: int,
    initial: dict[str, np.ndarray],
    persistent_initial_frame: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected = {
        key: [np.asarray(value) for value in list(history[key])[::frame_interval]]
        for key in ("front", "wrist", "state")
    }
    if persistent_initial_frame:
        for key in selected:
            selected[key][0] = initial[key].copy()
    return tuple(np.stack(selected[key]) for key in ("front", "wrist", "state"))


def choose_perturbation_frames(
    qpos: np.ndarray, length: int, count: int, lookahead: int
) -> list[int]:
    lower = max(1, int(round(0.20 * length)))
    upper = min(length - lookahead - 1, int(round(0.88 * length)))
    if upper <= lower:
        return []
    regular = np.linspace(lower, upper, max(count, 2)).round().astype(int)
    gripper = np.asarray(qpos[:length, -1] >= 0.5, dtype=np.int8)
    transitions = np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
    contact = np.concatenate([transitions + offset for offset in (-8, -4, 0, 4, 8)]) if transitions.size else np.empty(0, dtype=int)
    candidates = np.unique(np.concatenate([regular, contact]))
    candidates = candidates[(candidates >= lower) & (candidates <= upper)]
    if len(candidates) <= count:
        return candidates.astype(int).tolist()
    priority = np.zeros(len(candidates), dtype=np.float32)
    for transition in transitions:
        priority = np.maximum(priority, np.exp(-np.abs(candidates - transition) / 8.0))
    spacing = np.linspace(0.0, 1.0, len(candidates), dtype=np.float32)
    score = priority * 2.0 + np.minimum(spacing, 1.0 - spacing)
    chosen = np.sort(candidates[np.argsort(score)[-count:]])
    return chosen.astype(int).tolist()


def manipulation_phase(qpos: np.ndarray, frame: int, length: int) -> int:
    """Return approach/contact/manipulate/release/complete from train actions."""
    frame = int(np.clip(frame, 0, max(length - 1, 0)))
    if frame >= max(0, int(round(0.92 * length))):
        return 4
    gripper = np.asarray(qpos[:length, -1] >= 0.5, dtype=np.int8)
    transitions = np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
    closing = [int(index) for index in transitions if gripper[index] == 0]
    opening = [int(index) for index in transitions if gripper[index] == 1]
    if not closing:
        return 0 if frame < int(round(0.35 * length)) else 2
    first_close = closing[0]
    if frame < first_close - 4:
        return 0
    if frame <= first_close + 4:
        return 1
    next_open = next((index for index in opening if index > first_close), None)
    if next_open is None or frame < next_open - 4:
        return 2
    return 3


def route_features(
    frame: int,
    length: int,
    nominal_latent: np.ndarray,
    current_gripper: float,
    target_gripper: float,
    route_deviation_m: float,
) -> np.ndarray:
    """Build six runtime-reproducible route/controller features."""
    nominal = np.asarray(nominal_latent, dtype=np.float32)
    return np.asarray(
        [
            float(frame) / max(float(length - 1), 1.0),
            min(float(np.linalg.norm(nominal[:3])) / 0.10, 2.0),
            min(float(np.linalg.norm(nominal[3:6])) / 0.50, 2.0),
            float(current_gripper >= 0.5),
            float(target_gripper >= 0.5),
            min(max(float(route_deviation_m), 0.0) / 0.05, 2.0),
        ],
        dtype=np.float32,
    )


def safe_step(task_env, action: np.ndarray):
    try:
        return task_env.step(action), 1.0
    except Exception as error:
        if type(error).__name__ != "InvalidActionError":
            raise
        current = np.asarray(task_env._scene.get_observation().gripper_pose, dtype=np.float32)
        for scale in (0.5, 0.25):
            candidate = action.copy()
            candidate[:3] = current[:3] + scale * (action[:3] - current[:3])
            candidate[3:7] = current[3:7] + scale * (action[3:7] - current[3:7])
            candidate[3:7] /= max(float(np.linalg.norm(candidate[3:7])), 1e-8)
            try:
                return task_env.step(candidate), scale
            except Exception as recovery_error:
                if type(recovery_error).__name__ != "InvalidActionError":
                    raise
        raise error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-indices", nargs="+", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-episode", type=int, default=12)
    parser.add_argument("--lookahead", type=int, default=8)
    parser.add_argument("--perturbation-min-m", type=float, default=0.008)
    parser.add_argument("--perturbation-max-m", type=float, default=0.025)
    parser.add_argument("--max-episode-index", type=int, default=63)
    parser.add_argument(
        "--no-nominal-negatives",
        dest="include_nominal_negatives",
        action="store_false",
    )
    parser.set_defaults(include_nominal_negatives=True)
    parser.add_argument("--seed", type=int, default=91000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.resolve()
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("expected a formal EI-WAM RLBench manifest")
    if not manifest.get("collection_complete"):
        raise ValueError("correction collection requires a complete train manifest")
    if args.task not in manifest["tasks"]:
        raise ValueError(f"task is absent from formal manifest: {args.task}")
    selected_records = []
    by_episode = {
        int(record["episode_index"]): record
        for record in manifest["episodes"]
        if record["task"] == args.task
    }
    for episode_index in args.episode_indices:
        record = by_episode.get(int(episode_index))
        if record is None:
            raise ValueError(f"episode {episode_index} is absent for {args.task}")
        if record.get("split") != "train":
            raise ValueError(
                f"correction collection rejects non-train episode {episode_index}: "
                f"{record.get('split')}"
            )
        seed = int(record["seed"])
        if not 0 <= int(episode_index) <= int(args.max_episode_index):
            raise ValueError(
                f"correction episode exceeds the train-only ceiling: {episode_index}"
            )
        if not 730000 <= seed <= 730000 + int(args.max_episode_index):
            raise ValueError(f"correction seed is outside frozen train range: {seed}")
        selected_records.append(record)

    temporal = manifest["temporal_contract"]
    image_size = int(temporal["image_size"])
    context_frames = int(temporal["context_frames"])
    frame_interval = int(temporal["frame_interval"])
    persistent_initial_frame = bool(manifest.get("persistent_initial_frame", False))
    raw_context_frames = (context_frames - 1) * frame_interval + 1
    converted_root = Path(manifest["converted_root"])
    upstream = args.rlbench_root.resolve() / "rlbench_upstream"
    sys.path.insert(0, str(upstream))

    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    sys.path.insert(0, str(args.rlbench_root.resolve() / "controlvla_eval"))
    import rlbench_action_adapter

    action_mode = MoveArmThenGripper(
        EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()
    )
    environment = Environment(
        action_mode,
        obs_config=observation_config(image_size),
        headless=True,
    )
    environment.launch()
    task_env = environment.get_task(name_to_task_class(args.task))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episode_summaries = []
    skipped_episodes = []
    try:
        for record in selected_records:
            episode_index = int(record["episode_index"])
            episode_seed = int(record["seed"])
            episode_path = converted_root / record["relative_path"]
            ee_pose = np.load(episode_path / "ee_pose.npy", mmap_mode="r")
            qpos = np.load(episode_path / "qpos.npy", mmap_mode="r")
            length = min(len(ee_pose), len(qpos))
            chosen_frames = set(
                choose_perturbation_frames(
                    qpos, length, args.samples_per_episode, args.lookahead
                )
            )
            rng = np.random.default_rng(args.seed + episode_index)
            np.random.seed(episode_seed)
            task_env.set_variation(int(record["variation"]))
            _, observation = task_env.reset()
            history = {
                key: deque(maxlen=raw_context_frames)
                for key in ("front", "wrist", "state")
            }
            append_observation(history, observation)
            initial = {key: np.asarray(history[key][0]).copy() for key in history}
            samples = {key: [] for key in (
                "context_front", "context_wrist", "robot_state",
                "target_absolute", "target_latent", "nominal_latent",
                "route_features", "phase_label", "recovery_required",
                "perturbation_xyz",
                "source_frame", "replay_scale", "correction_scale",
            )}
            replay_errors = []
            frame = 0
            while frame < length - 1:
                if frame in chosen_frames and frame + args.lookahead < length:
                    future = min(frame + args.lookahead, length - 1)
                    future_target = canonical_pose_action(
                        ee_pose[future], qpos[future, -1]
                    )
                    current_pose = np.asarray(
                        observation.gripper_pose, dtype=np.float32
                    ).copy()
                    current_gripper = float(observation.gripper_open >= 0.5)
                    live_nominal = rlbench_action_adapter.absolute_action_to_latent(
                        future_target, current_pose
                    )
                    phase = manipulation_phase(qpos, frame, length)
                    if args.include_nominal_negatives:
                        front, wrist, state = model_context(
                            history,
                            frame_interval,
                            initial,
                            persistent_initial_frame,
                        )
                        samples["context_front"].append(front)
                        samples["context_wrist"].append(wrist)
                        samples["robot_state"].append(state)
                        samples["target_absolute"].append(future_target)
                        samples["target_latent"].append(live_nominal)
                        samples["nominal_latent"].append(live_nominal)
                        samples["route_features"].append(
                            route_features(
                                frame, length, live_nominal, current_gripper,
                                float(future_target[-1]),
                                float(np.linalg.norm(
                                    current_pose[:3]
                                    - np.asarray(ee_pose[frame, :3], dtype=np.float32)
                                )),
                            )
                        )
                        samples["phase_label"].append(phase)
                        samples["recovery_required"].append(0.0)
                        samples["perturbation_xyz"].append(
                            np.zeros(3, dtype=np.float32)
                        )
                        samples["source_frame"].append(frame)
                        samples["replay_scale"].append(1.0)
                        samples["correction_scale"].append(1.0)

                    direction = rng.normal(size=3).astype(np.float32)
                    direction /= max(float(np.linalg.norm(direction)), 1e-8)
                    magnitude = float(
                        rng.uniform(args.perturbation_min_m, args.perturbation_max_m)
                    )
                    perturb_action = canonical_pose_action(
                        np.concatenate(
                            [current_pose[:3] + magnitude * direction, current_pose[3:7]]
                        ),
                        float(observation.gripper_open),
                    )
                    try:
                        (observation, _, terminated), perturb_scale = safe_step(
                            task_env, perturb_action
                        )
                    except Exception as error:
                        replay_errors.append(
                            {"frame": frame, "stage": "perturb", "error": f"{type(error).__name__}: {error}"}
                        )
                        frame += 1
                        continue
                    append_observation(history, observation)
                    front, wrist, state = model_context(
                        history,
                        frame_interval,
                        initial,
                        persistent_initial_frame,
                    )
                    # The expert recovery returns to the unperturbed route
                    # state.  Jumping directly to the lookahead target was the
                    # failure mode of the earlier correction collector.
                    target = canonical_pose_action(ee_pose[frame], qpos[frame, -1])
                    current_after_perturb = np.asarray(
                        observation.gripper_pose, dtype=np.float32
                    )
                    latent = rlbench_action_adapter.absolute_action_to_latent(
                        target, current_after_perturb
                    )
                    nominal = rlbench_action_adapter.absolute_action_to_latent(
                        future_target, current_after_perturb
                    )
                    samples["context_front"].append(front)
                    samples["context_wrist"].append(wrist)
                    samples["robot_state"].append(state)
                    samples["target_absolute"].append(target)
                    samples["target_latent"].append(latent)
                    samples["nominal_latent"].append(nominal)
                    samples["route_features"].append(
                        route_features(
                            frame, length, nominal,
                            float(observation.gripper_open >= 0.5),
                            float(target[-1]),
                            float(np.linalg.norm(
                                current_after_perturb[:3] - target[:3]
                            )),
                        )
                    )
                    samples["phase_label"].append(phase)
                    samples["recovery_required"].append(1.0)
                    samples["perturbation_xyz"].append(
                        np.asarray(observation.gripper_pose[:3], dtype=np.float32)
                        - current_pose[:3]
                    )
                    samples["source_frame"].append(frame)
                    samples["replay_scale"].append(perturb_scale)
                    try:
                        (observation, _, terminated), correction_scale = safe_step(
                            task_env, target
                        )
                    except Exception as error:
                        replay_errors.append(
                            {"frame": frame, "stage": "correction", "error": f"{type(error).__name__}: {error}"}
                        )
                        break
                    samples["correction_scale"].append(correction_scale)
                    append_observation(history, observation)
                    chosen_frames.discard(frame)
                    if terminated:
                        break
                    continue

                target = canonical_pose_action(ee_pose[frame + 1], qpos[frame + 1, -1])
                try:
                    (observation, _, terminated), _ = safe_step(task_env, target)
                except Exception as error:
                    replay_errors.append(
                        {"frame": frame, "stage": "replay", "error": f"{type(error).__name__}: {error}"}
                    )
                    break
                append_observation(history, observation)
                frame += 1
                if terminated:
                    break

            sample_count = min(len(values) for values in samples.values()) if samples else 0
            if sample_count == 0:
                skipped_episodes.append({
                    "episode_index": episode_index,
                    "seed": episode_seed,
                    "split": "train",
                    "reason": "no_valid_correction_samples",
                    "replay_errors": replay_errors,
                })
                print(
                    f"[correction] skipped {args.task} episode={episode_index} "
                    f"reason=no_valid_correction_samples",
                    flush=True,
                )
                continue
            payload = {
                "context_front": np.asarray(samples["context_front"][:sample_count], dtype=np.uint8),
                "context_wrist": np.asarray(samples["context_wrist"][:sample_count], dtype=np.uint8),
                "robot_state": np.asarray(samples["robot_state"][:sample_count], dtype=np.float32),
                "target_absolute": np.asarray(samples["target_absolute"][:sample_count], dtype=np.float32),
                "target_latent": np.asarray(samples["target_latent"][:sample_count], dtype=np.float32),
                "nominal_latent": np.asarray(samples["nominal_latent"][:sample_count], dtype=np.float32),
                "route_features": np.asarray(samples["route_features"][:sample_count], dtype=np.float32),
                "phase_label": np.asarray(samples["phase_label"][:sample_count], dtype=np.int64),
                "recovery_required": np.asarray(samples["recovery_required"][:sample_count], dtype=np.float32),
                "perturbation_xyz": np.asarray(samples["perturbation_xyz"][:sample_count], dtype=np.float32),
                "source_frame": np.asarray(samples["source_frame"][:sample_count], dtype=np.int32),
                "replay_scale": np.asarray(samples["replay_scale"][:sample_count], dtype=np.float32),
                "correction_scale": np.asarray(samples["correction_scale"][:sample_count], dtype=np.float32),
            }
            output = args.output_dir / f"episode_{episode_index:03d}.npz"
            with output.open("wb") as handle:
                np.savez_compressed(handle, **payload)
            summary = {
                "episode_index": episode_index,
                "seed": episode_seed,
                "split": "train",
                "sample_count": sample_count,
                "payload": output.name,
                "payload_sha256": sha256(output),
                "replay_errors": replay_errors,
            }
            episode_summaries.append(summary)
            print(f"[correction] {args.task} episode={episode_index} samples={sample_count}", flush=True)
    finally:
        environment.shutdown()

    artifact = {
        "schema": "sparseroute-wam.rlbench-contact-recovery.v2",
        "protocol": manifest["protocol"],
        "task": args.task,
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "formal_manifest": str(manifest_path),
        "formal_manifest_sha256": sha256(manifest_path),
        "collector_config": {
            "samples_per_episode": args.samples_per_episode,
            "lookahead_frames": args.lookahead,
            "perturbation_min_m": args.perturbation_min_m,
            "perturbation_max_m": args.perturbation_max_m,
            "max_episode_index": args.max_episode_index,
            "include_nominal_negatives": args.include_nominal_negatives,
            "context_frames": context_frames,
            "frame_interval": frame_interval,
            "persistent_initial_frame": persistent_initial_frame,
            "runtime_inputs": "front_rgb+wrist_rgb+ee_pose+gripper",
            "route_features": [
                "route_progress",
                "nominal_translation_norm",
                "nominal_rotation_norm",
                "current_gripper",
                "target_gripper",
                "route_translation_deviation",
            ],
            "training_only_privilege": "official train demonstration future EE pose",
        },
        "phase_classes": ["approach", "contact", "manipulate", "release", "complete"],
        "sample_count": int(sum(item["sample_count"] for item in episode_summaries)),
        "episodes": episode_summaries,
        "skipped_episodes": skipped_episodes,
    }
    output_manifest = args.output_dir / "manifest.json"
    output_manifest.write_text(json.dumps(artifact, indent=2))
    print(f"[correction] wrote {output_manifest} samples={artifact['sample_count']}", flush=True)


if __name__ == "__main__":
    main()
