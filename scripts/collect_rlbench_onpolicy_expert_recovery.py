#!/usr/bin/env python3
"""Collect successful expert continuations from EI-WAM train-seed rollouts.

This is training-only DAgger-style data collection.  The policy is run for a
fixed number of steps on original training seeds (0..63); RLBench's scripted
expert then continues from the *actual* policy-induced state.  No expert or
trajectory replay is used by the inference policy or on gate/test seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from collect_rlbench_expert_recovery_demos import complete, save_demo


def build_point_route_features(front_rgb, wrist_rgb, front_points, wrist_points,
                               ee_xyz, grid_size=16):
    """NumPy-only equivalent of the PointRoute metric two-camera input contract."""
    arrays = []
    for camera_index, (rgb, points) in enumerate((
        (front_rgb, front_points), (wrist_rgb, wrist_points),
    )):
        rgb = np.asarray(rgb, np.uint8)
        points = np.asarray(points, np.float32)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or points.shape != rgb.shape:
            raise ValueError("PointRoute RGB and point clouds are not aligned")
        rows = np.linspace(0, rgb.shape[0] - 1, grid_size).round().astype(int)
        cols = np.linspace(0, rgb.shape[1] - 1, grid_size).round().astype(int)
        sampled_rgb = rgb[np.ix_(rows, cols)].reshape(-1, 3).astype(np.float32)
        sampled_points = points[np.ix_(rows, cols)].reshape(-1, 3)
        origin = np.asarray(ee_xyz, np.float32).reshape(1, 3)
        valid = np.all(np.isfinite(sampled_points), axis=1, keepdims=True)
        sampled_points = np.where(valid, sampled_points, origin)
        relative = np.clip((sampled_points - origin) / 0.5, -4.0, 4.0)
        colour = sampled_rgb / 127.5 - 1.0
        camera = np.zeros((len(relative), 2), np.float32)
        camera[:, camera_index] = 1.0
        feature = np.concatenate((relative, colour, camera), axis=1)
        if not np.isfinite(feature).all():
            raise ValueError("PointRoute point feature contains NaN/Inf")
        arrays.append(feature.astype(np.float32))
    return np.concatenate(arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-start", type=int, required=True)
    parser.add_argument("--episode-end", type=int, required=True)
    parser.add_argument("--rollout-steps", type=int,
                        choices=(10, 20, 30, 35, 40, 80, 120, 160, 200, 240, 320, 360),
                        required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--behavior-module-checkpoint", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--preserve-prefix-context", action="store_true")
    parser.add_argument("--trace-root", type=Path, default=None)
    parser.add_argument("--point-cache-root", type=Path, default=None)
    parser.add_argument("--image-size", type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    if args.preserve_prefix_context and args.trace_root is None:
        raise ValueError("contextual collection requires --trace-root")
    if args.point_cache_root is not None and not args.preserve_prefix_context:
        raise ValueError("point-route recovery cache needs complete prefix context")
    if not 0 <= args.episode_start < args.episode_end <= 64:
        raise ValueError("only optimization episodes 0..63 may be collected")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    if (args.behavior_module_checkpoint is not None
            and not args.behavior_module_checkpoint.is_file()):
        raise FileNotFoundError(args.behavior_module_checkpoint)
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported EI-WAM manifest")
    records = {
        int(row["episode_index"]): row for row in manifest["episodes"]
        if row["task"] == args.task and row["split"] == "train"
    }
    for index in range(args.episode_start, args.episode_end):
        row = records.get(index)
        if row is None or int(row["seed"]) != 730000 + index:
            raise ValueError(f"missing locked train-only episode {index}")

    sys.path.insert(0, str(args.rlbench_root / "rlbench_upstream"))
    sys.path.insert(0, str(args.rlbench_root / "controlvla_eval"))
    import run_rlbench_eval as evaluation
    import rlbench_action_adapter
    from policy_bridge import PolicyClient
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment
    from rlbench.utils import name_to_task_class

    class SafeMoveArmThenGripper(MoveArmThenGripper):
        """Same task-agnostic zero-arm-motion guard as official local runner."""

        def action(self, scene, action):
            arm_size = int(np.prod(self.arm_action_mode.action_shape(scene)))
            arm_action = np.asarray(action[:arm_size], dtype=np.float32)
            gripper_action = np.asarray(action[arm_size:], dtype=np.float32)
            current = np.asarray(scene.robot.arm.get_tip().get_pose(), np.float32)
            current_q = evaluation.normalize_quaternion_xyzw(current[3:7])
            target_q = evaluation.normalize_quaternion_xyzw(arm_action[3:7])
            position_delta = float(np.linalg.norm(arm_action[:3] - current[:3]))
            rotation_delta = 2.0 * float(np.arccos(np.clip(
                abs(float(np.dot(current_q, target_q))), 0.0, 1.0,
            )))
            if position_delta <= 1e-5 and rotation_delta <= 1e-4:
                self.gripper_action_mode.action(scene, gripper_action)
                return
            super().action(scene, action)

    env = Environment(
        SafeMoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete()),
        obs_config=evaluation.make_observation_config(args.image_size, True), headless=True,
    )
    env.launch()
    client = PolicyClient(args.host, args.port)
    client.connect()
    adapter_sha256 = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    behavior_module_sha256 = (hashlib.sha256(
        args.behavior_module_checkpoint.read_bytes()).hexdigest()
        if args.behavior_module_checkpoint is not None else None)
    collected = skipped = failed = 0
    try:
        ping = client.ping()
        if int(ping.get("action_dim", 8)) != 8:
            raise RuntimeError(f"policy action dimension is not 8: {ping}")
        task = env.get_task(name_to_task_class(args.task))
        for source_index in range(args.episode_start, args.episode_end):
            row = records[source_index]
            seed = int(row["seed"])
            slot = {20: 0, 40: 1, 80: 2, 10: 3, 160: 4, 240: 5,
                    120: 6, 200: 7, 320: 8, 360: 9,
                    30: 10, 35: 11}[args.rollout_steps]
            new_index = (
                (3000 if args.preserve_prefix_context else 2000)
                + source_index * 16 + slot
            )
            path = args.output_root / (
                f"{args.task}__variation{row['variation']}__episode{new_index}"
            )
            if complete(path):
                if args.point_cache_root is not None:
                    cache = (args.point_cache_root / args.task /
                             f"variation{int(row['variation'])}" / f"episode{new_index}")
                    if not (Path(f"{cache}.points.npy").is_file()
                            and Path(f"{cache}.states.npy").is_file()):
                        raise RuntimeError(f"complete RGB recovery is missing point cache: {cache}")
                skipped += 1
                continue
            if path.exists():
                raise RuntimeError(f"incomplete output exists; inspect before retry: {path}")
            random.seed(seed)
            np.random.seed(seed)
            try:
                trace_dir = None
                previous_trace_dir = os.environ.get("EIWAM_RLBENCH_OBSERVATION_TRACE_DIR")
                previous_trace_stride = os.environ.get("EIWAM_RLBENCH_OBSERVATION_TRACE_STRIDE")
                if args.preserve_prefix_context:
                    trace_dir = args.trace_root / args.task / f"seed{seed}_steps{args.rollout_steps}"
                    trace_dir.mkdir(parents=True, exist_ok=False)
                    os.environ["EIWAM_RLBENCH_OBSERVATION_TRACE_DIR"] = str(trace_dir)
                    os.environ["EIWAM_RLBENCH_OBSERVATION_TRACE_STRIDE"] = "1"
                try:
                    result = evaluation.run_one_rollout(
                        task, client, args.task, int(row["variation"]),
                        args.rollout_steps, True, False, seed,
                        use_point_cloud=True,
                        environment_step_timeout_seconds=60,
                    )
                finally:
                    for name, previous in (
                        ("EIWAM_RLBENCH_OBSERVATION_TRACE_DIR", previous_trace_dir),
                        ("EIWAM_RLBENCH_OBSERVATION_TRACE_STRIDE", previous_trace_stride),
                    ):
                        if previous is None:
                            os.environ.pop(name, None)
                        else:
                            os.environ[name] = previous
                if result["error"] is not None:
                    raise RuntimeError(f"on-policy prefix failed: {result['error']}")
                if result["success"]:
                    skipped += 1
                    print(json.dumps({"event": "already_succeeded", "task": args.task,
                                      "source_index": source_index}), flush=True)
                    continue
                final_observation = task.get_observation()
                final_pose = np.asarray(final_observation.gripper_pose, np.float32)
                final_qpos = evaluation.qpos_from_observation(final_observation)
                predicted_absolute = evaluation.canonicalize_action(
                    client.act(
                        np.asarray(final_observation.front_rgb, np.uint8),
                        final_qpos[:7], float(final_qpos[7]), final_pose,
                        str(result["instruction"]),
                        np.asarray(final_observation.wrist_rgb, np.uint8),
                        front_points=np.asarray(
                            final_observation.front_point_cloud, np.float32,
                        ),
                        wrist_points=np.asarray(
                            final_observation.wrist_point_cloud, np.float32,
                        ),
                    ),
                    fallback_pose=final_pose,
                )
                predicted_latent = rlbench_action_adapter.absolute_action_to_latent(
                    predicted_absolute, final_pose,
                )
                demo = task._scene.get_demo(record=True, randomly_place=False)
                success, _ = task._task.success()
                if not success:
                    raise RuntimeError("scripted expert did not succeed")
                first_pose = np.asarray(demo[0].gripper_pose, np.float32)
                if np.linalg.norm(first_pose[:3] - final_pose[:3]) > 0.002:
                    raise RuntimeError("expert demo did not start at on-policy state")
                if len(demo) < 9:
                    raise RuntimeError("expert continuation has fewer than 9 frames")
                next_pose = np.asarray(demo[1].gripper_pose, np.float32)
                next_gripper = float(demo[1].gripper_open >= 0.5)
                expert_latent = rlbench_action_adapter.absolute_action_to_latent(
                    np.concatenate((next_pose, [next_gripper])), first_pose,
                )
                prefix = []
                if args.preserve_prefix_context:
                    trace_paths = sorted(trace_dir.glob("step_*.npz"))
                    if len(trace_paths) != args.rollout_steps:
                        raise RuntimeError(
                            f"expected {args.rollout_steps} prefix states; got {len(trace_paths)}"
                        )
                    for trace_path in trace_paths:
                        with np.load(trace_path, allow_pickle=False) as trace:
                            qpos = np.asarray(trace["qpos"], np.float32)
                            if qpos.shape != (8,):
                                raise ValueError(f"invalid prefix qpos: {trace_path}")
                            prefix.append(SimpleNamespace(
                                gripper_pose=np.asarray(trace["ee_pose"], np.float32),
                                joint_positions=qpos[:7].copy(),
                                gripper_open=float(qpos[7]),
                                front_rgb=np.asarray(trace["front_rgb"], np.uint8),
                                wrist_rgb=np.asarray(trace["wrist_rgb"], np.uint8),
                                front_point_cloud=np.asarray(trace["front_points"], np.float32),
                                wrist_point_cloud=np.asarray(trace["wrist_points"], np.float32),
                            ))
                    if np.linalg.norm(
                        np.asarray(prefix[-1].gripper_pose[:3]) - final_pose[:3]
                    ) > 0.05:
                        raise RuntimeError("prefix-final state jump exceeds 50 mm")
                combined_demo = prefix + list(demo)
                point_features = point_states = None
                if args.point_cache_root is not None:
                    point_features = np.stack([
                        build_point_route_features(
                            obs.front_rgb, obs.wrist_rgb,
                            obs.front_point_cloud, obs.wrist_point_cloud,
                            np.asarray(obs.gripper_pose, np.float32)[:3], 16,
                        ) for obs in combined_demo
                    ])
                    point_states = np.stack([
                        np.concatenate((np.asarray(obs.gripper_pose, np.float32),
                                        [float(obs.gripper_open >= 0.5)]))
                        for obs in combined_demo
                    ]).astype(np.float32)
                    if point_features.shape != (len(combined_demo), 512, 8):
                        raise ValueError("on-policy point feature shape mismatch")
                save_demo(path, combined_demo, provenance={
                    "schema": (
                        "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1"
                        if args.preserve_prefix_context
                        else "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1"
                    ),
                    "split": "train", "task": args.task,
                    "variation": int(row["variation"]),
                    "episode_index": new_index,
                    "origin_train_episode_index": source_index,
                    "origin_train_seed": seed,
                    "onpolicy_prefix_steps": int(result["steps"]),
                    "min_training_timestep": len(prefix),
                    "expert_recovery_frames": len(demo),
                    "contextual_history_preserved": bool(args.preserve_prefix_context),
                    "onpolicy_prefix_success": False,
                    "onpolicy_prefix_error": None,
                    "predicted_first_latent_action": predicted_latent.tolist(),
                    "expert_first_latent_action": expert_latent.tolist(),
                    "first_action_position_error_m": float(np.linalg.norm(
                        predicted_latent[:3] - expert_latent[:3],
                    )),
                    "expert_final_success": True,
                    "observation_image_size": args.image_size,
                    "behavior_adapter_sha256": adapter_sha256,
                    "behavior_module_sha256": behavior_module_sha256,
                    "benchmark_evaluation": False,
                    "official_validation_used": False,
                    "sealed_test_used": False,
                }, action_adapter=rlbench_action_adapter)
                if args.point_cache_root is not None:
                    cache = (args.point_cache_root / args.task /
                             f"variation{int(row['variation'])}" / f"episode{new_index}")
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    points_path = Path(f"{cache}.points.npy")
                    states_path = Path(f"{cache}.states.npy")
                    if points_path.exists() or states_path.exists():
                        raise FileExistsError(f"on-policy point cache collision: {cache}")
                    np.save(points_path, point_features)
                    np.save(states_path, point_states)
                collected += 1
                print(json.dumps({"event": "collected", "task": args.task,
                                  "source_index": source_index, "frames": len(demo),
                                  "path": str(path)}), flush=True)
            except Exception as error:
                failed += 1
                print(json.dumps({"event": "failed", "task": args.task,
                                  "source_index": source_index,
                                  "error": f"{type(error).__name__}: {error}"}), flush=True)
    finally:
        client.close()
        env.shutdown()
    print(json.dumps({"collected": collected, "skipped": skipped,
                      "failed": failed, "source_train_range": [
                          args.episode_start, args.episode_end - 1,
                      ]}), flush=True)


if __name__ == "__main__":
    main()
