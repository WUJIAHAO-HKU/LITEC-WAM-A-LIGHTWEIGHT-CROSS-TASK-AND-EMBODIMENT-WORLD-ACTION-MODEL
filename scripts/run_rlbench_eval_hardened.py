#!/usr/bin/env python3
"""RLBench rollout harness for a remote ControlVLA policy server.

The harness intentionally lives in the local RLBench simulator environment.
It creates the same fixed 8-D pose-planning action mode used by conversion and
rejects malformed policy outputs before they reach `task.step`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import numpy as np

from paths import RESULTS_ROOT, UPSTREAM_ROOT
from policy_bridge import PolicyClient
from rlbench_action_adapter import ACTION_DIM, ACTION_MODE_NAME, assert_action_contract, canonicalize_action, normalize_quaternion_xyzw, pose_from_observation, qpos_from_observation


class EnvironmentStepTimeoutError(TimeoutError):
    """Raised when one RLBench planning action exceeds its wall-time budget."""


@contextmanager
def environment_step_timeout(seconds: Optional[float]):
    """Interrupt a runaway planning action without changing normal actions.

    RLBench's planning action contains an unbounded ``while not done`` path
    execution loop.  The guard is optional and defaults off.  When enabled, a
    timeout is reported as an episode error/failure; it is never retried or
    converted into a success.
    """
    if seconds is None or float(seconds) <= 0.0:
        yield
        return
    if not hasattr(signal, "SIGALRM"):
        raise RuntimeError("environment-step timeout requires SIGALRM support")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def _raise_timeout(_signum, _frame):
        raise EnvironmentStepTimeoutError(
            f"RLBench environment step exceeded {float(seconds):.3f} seconds"
        )

    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)


def add_upstream_to_path() -> None:
    path = str(UPSTREAM_ROOT)
    if path not in sys.path:
        sys.path.insert(0, path)


def make_observation_config(image_size: int, use_point_cloud: bool = False):
    from rlbench.observation_config import ObservationConfig
    config = ObservationConfig()
    config.set_all(False)
    config.front_camera.rgb = True
    config.wrist_camera.rgb = True
    config.front_camera.depth = use_point_cloud
    config.wrist_camera.depth = use_point_cloud
    config.front_camera.point_cloud = use_point_cloud
    config.wrist_camera.point_cloud = use_point_cloud
    config.front_camera.depth_in_meters = True
    config.wrist_camera.depth_in_meters = True
    config.front_camera.image_size = [image_size, image_size]
    config.wrist_camera.image_size = [image_size, image_size]
    config.joint_positions = True
    config.gripper_open = True
    config.gripper_pose = True
    return config


def task_class(name: str):
    from rlbench.utils import name_to_task_class
    return name_to_task_class(name)


def interpolate_safe_action(current_pose: np.ndarray, target_action: np.ndarray, factor: float) -> np.ndarray:
    """Shorten an unreachable Cartesian command without changing its intent."""
    factor = float(np.clip(factor, 0.0, 1.0))
    current = np.asarray(current_pose, dtype=np.float32)
    target = np.asarray(target_action, dtype=np.float32)
    current_quat = normalize_quaternion_xyzw(current[3:7])
    target_quat = normalize_quaternion_xyzw(target[3:7])
    if float(np.dot(current_quat, target_quat)) < 0.0:
        target_quat = -target_quat
    quaternion = normalize_quaternion_xyzw((1.0 - factor) * current_quat + factor * target_quat)
    return canonicalize_action(np.concatenate([
        current[:3] + factor * (target[:3] - current[:3]),
        quaternion,
        [target[7]],
    ]))


def latency_summary_ms(samples: list[float]) -> dict:
    """Summarize wall-clock samples without changing rollout behavior."""
    values = np.asarray(samples, dtype=np.float64) * 1000.0
    if values.size == 0:
        return {"count": 0, "total": 0.0, "mean": None, "p50": None, "p95": None, "max": None}
    return {
        "count": int(values.size),
        "total": float(values.sum()),
        "mean": float(values.mean()),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def resolve_evaluation_plan(args: argparse.Namespace) -> dict:
    """Resolve task-specific variations and the locked validation/test seeds."""
    if args.protocol_manifest is None:
        if not args.tasks:
            raise ValueError("--tasks is required when --protocol-manifest is not supplied")
        variations = args.variations if args.variations is not None else [0]
        return {
            "protocol_manifest": None,
            "protocol": "custom",
            "split": "custom",
            "tasks": list(args.tasks),
            "task_variations": {name: list(variations) for name in args.tasks},
            "episodes": args.episodes_per_variation if args.episodes_per_variation is not None else 5,
            "seed_base": args.seed_base if args.seed_base is not None else 42,
            "max_steps": args.max_steps if args.max_steps is not None else 400,
        }

    if args.variations is not None:
        raise ValueError("--variations cannot override a locked --protocol-manifest")
    manifest_path = Path(args.protocol_manifest).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text())
    declared_tasks = [str(item["task"]) for item in manifest["tasks"]]
    tasks = list(args.tasks) if args.tasks else declared_tasks
    unknown = sorted(set(tasks) - set(declared_tasks))
    if unknown:
        raise ValueError(f"tasks absent from protocol manifest: {unknown}")

    declared_variations = {
        str(item["task"]): int(item["variation"])
        for item in manifest["tasks"]
    }
    declared_variations.update({
        str(name): int(variation)
        for name, variation in manifest.get("variation_policy", {}).get("task_variations", {}).items()
    })
    policy = manifest["selection_policy"]
    split_key = "sealed_test" if args.split == "sealed_test" else "validation"
    seed_start, seed_end = [int(value) for value in policy["seed_ranges"][split_key]]
    episodes = args.episodes_per_variation
    if episodes is None:
        episodes = int(policy[f"{split_key}_rollouts_per_task"])
    seed_base = seed_start if args.seed_base is None else int(args.seed_base)
    if seed_base < seed_start or seed_base + episodes - 1 > seed_end:
        raise ValueError(
            f"{args.split} seeds must stay within [{seed_start}, {seed_end}]; "
            f"received [{seed_base}, {seed_base + episodes - 1}]"
        )
    return {
        "protocol_manifest": str(manifest_path),
        "protocol": str(manifest.get("protocol", "unknown")),
        "split": args.split,
        "tasks": tasks,
        "task_variations": {name: [declared_variations[name]] for name in tasks},
        "episodes": int(episodes),
        "seed_base": seed_base,
        "max_steps": int(args.max_steps if args.max_steps is not None else policy["rollout_max_steps"]),
    }


def run_one_rollout(task_env, client: PolicyClient, task_name: str, variation: int, max_steps: int,
                    use_wrist: bool, record_video: bool, episode_seed: int,
                    use_point_cloud: bool = False,
                    record_validation_diagnostics: bool = False,
                    state_bank_root: Optional[Path] = None,
                    environment_step_timeout_seconds: Optional[float] = None) -> dict:
    random.seed(episode_seed)
    np.random.seed(episode_seed)
    task_env.set_variation(variation)
    state_bank_entry = None
    expected_fingerprints = None
    if state_bank_root is not None:
        state_bank_entry = (
            Path(state_bank_root) / task_name / f"variation{variation}"
            / f"seed{episode_seed}.npz"
        )
        if not state_bank_entry.is_file():
            raise FileNotFoundError(f"missing fixed-state bank entry: {state_bank_entry}")
        with np.load(state_bank_entry, allow_pickle=False) as artifact:
            if str(np.asarray(artifact["schema"]).item()) != "eiwam.rlbench-fixed-reset-state.v1":
                raise ValueError(f"unsupported fixed-state bank entry: {state_bank_entry}")
            if int(np.asarray(artifact["seed"]).item()) != episode_seed:
                raise ValueError(f"fixed-state seed mismatch: {state_bank_entry}")
            if str(np.asarray(artifact["task"]).item()) != task_name:
                raise ValueError(f"fixed-state task mismatch: {state_bank_entry}")
            if int(np.asarray(artifact["variation"]).item()) != variation:
                raise ValueError(f"fixed-state variation mismatch: {state_bank_entry}")
            random_state = (
                str(np.asarray(artifact["rng_algorithm"]).item()),
                np.asarray(artifact["rng_keys"], np.uint32),
                int(np.asarray(artifact["rng_position"]).item()),
                int(np.asarray(artifact["rng_has_gauss"]).item()),
                float(np.asarray(artifact["rng_cached_gaussian"]).item()),
            )
            reset_attempts = int(np.asarray(artifact["reset_attempts"]).item())
            expected_fingerprints = {
                "front_rgb_sha256": str(np.asarray(artifact["front_rgb_sha256"]).item()),
                "front_point_cloud_sha256": str(
                    np.asarray(artifact["front_point_cloud_sha256"]).item()
                ),
            }
        np.random.set_state(random_state)

        class FixedResetReplay:
            num_reset_attempts = reset_attempts

        descriptions, observation = task_env.reset(FixedResetReplay())
    else:
        descriptions, observation = task_env.reset()
    initial_observation_fingerprint = {
        "front_rgb_sha256": hashlib.sha256(
            np.ascontiguousarray(observation.front_rgb, dtype=np.uint8).tobytes()
        ).hexdigest(),
        "front_point_cloud_sha256": (
            hashlib.sha256(
                np.ascontiguousarray(
                    observation.front_point_cloud, dtype=np.float32
                ).tobytes()
            ).hexdigest()
            if use_point_cloud and observation.front_point_cloud is not None
            else None
        ),
    }
    if (
        expected_fingerprints is not None
        and initial_observation_fingerprint != expected_fingerprints
    ):
        raise RuntimeError(
            "fixed-state replay fingerprint mismatch: "
            f"expected={expected_fingerprints} actual={initial_observation_fingerprint}"
        )
    instruction = str(descriptions[0] if descriptions else task_name.replace("_", " "))
    client.reset(instruction=instruction, task_name=task_name, seed=episode_seed)
    validation_task_state = None
    if record_validation_diagnostics:
        # Validation-only privileged state is written to the result artifact for
        # diagnosis, but is never passed to the policy client or action loop.
        validation_task_state = np.asarray(
            task_env._task.get_low_dim_state(), dtype=np.float32
        ).reshape(-1)
    frames = []
    success = False
    terminated = False
    error = None
    last_action = None
    last_ee_pose = None
    recovery_scales = []
    policy_act_seconds = []
    environment_step_seconds = []
    rollout_started = time.perf_counter()
    steps = 0
    try:
        for steps in range(1, max_steps + 1):
            focus = np.asarray(observation.front_rgb, dtype=np.uint8)
            wrist = np.asarray(observation.wrist_rgb, dtype=np.uint8) if use_wrist and observation.wrist_rgb is not None else None
            qpos = qpos_from_observation(observation)
            last_ee_pose = pose_from_observation(observation)
            policy_started = time.perf_counter()
            front_points = (
                np.asarray(observation.front_point_cloud, dtype=np.float32)
                if use_point_cloud else None
            )
            wrist_points = (
                np.asarray(observation.wrist_point_cloud, dtype=np.float32)
                if use_point_cloud and use_wrist else None
            )
            raw_action = client.act(
                focus, qpos[:7], float(qpos[7]), last_ee_pose, instruction, wrist,
                front_points=front_points, wrist_points=wrist_points,
            )
            policy_act_seconds.append(time.perf_counter() - policy_started)
            action = canonicalize_action(raw_action, fallback_pose=last_ee_pose)
            assert_action_contract(action)
            last_action = action.copy()
            environment_step_started = time.perf_counter()
            try:
                with environment_step_timeout(environment_step_timeout_seconds):
                    observation, reward, terminated = task_env.step(action)
            except Exception as step_error:
                if type(step_error).__name__ != "InvalidActionError":
                    raise
                for recovery_scale in (0.5, 0.25, 0.0):
                    candidate = interpolate_safe_action(last_ee_pose, action, recovery_scale)
                    try:
                        with environment_step_timeout(environment_step_timeout_seconds):
                            observation, reward, terminated = task_env.step(candidate)
                        last_action = candidate
                        recovery_scales.append(recovery_scale)
                        break
                    except Exception as recovery_error:
                        if type(recovery_error).__name__ != "InvalidActionError":
                            raise
                else:
                    raise step_error
            finally:
                environment_step_seconds.append(time.perf_counter() - environment_step_started)
            # RLBench termination is not itself proof of task completion.
            success = bool(reward > 0.0)
            if (
                os.environ.get("EIWAM_RLBENCH_DEBUG_PUT_STATE", "0") == "1"
                and task_name == "put_umbrella_in_umbrella_stand"
                and (steps % 10 == 0 or float(action[7]) >= 0.5 or success)
            ):
                # Selection-only diagnostics.  This state is printed after the
                # action and is never passed to the policy client or controller.
                from pyrep.objects.proximity_sensor import ProximitySensor
                from pyrep.objects.shape import Shape

                debug_umbrella = Shape("umbrella")
                debug_sensor = ProximitySensor("success")
                print(
                    "[eiwam-debug-only] put state "
                    f"step={steps} reward={float(reward):.1f} "
                    f"detected={debug_sensor.is_detected(debug_umbrella)} "
                    f"umbrella_position={debug_umbrella.get_position()} "
                    f"umbrella_quaternion={debug_umbrella.get_quaternion()} "
                    f"sensor_position={debug_sensor.get_position()} "
                    f"ee_position={last_ee_pose[:3].tolist()} "
                    f"gripper_command={float(action[7]):.1f}",
                    flush=True,
                )
            if record_video:
                frames.append(focus)
            if terminated:
                break
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    validation_final_ee_distance = None
    if (
        validation_task_state is not None
        and validation_task_state.size >= 3
        and last_ee_pose is not None
    ):
        validation_final_ee_distance = float(
            np.linalg.norm(last_ee_pose[:3] - validation_task_state[:3])
        )
    return {
        "task": task_name,
        "variation": variation,
        "seed": int(episode_seed),
        "instruction": instruction,
        "initial_observation_fingerprint": initial_observation_fingerprint,
        "fixed_state_bank_entry": str(state_bank_entry) if state_bank_entry else None,
        "steps": steps,
        "success": success,
        "terminated": bool(terminated),
        "error": error,
        "last_ee_pose": last_ee_pose.astype(float).tolist() if last_ee_pose is not None else None,
        "last_action": last_action.astype(float).tolist() if last_action is not None else None,
        "recovery_count": len(recovery_scales),
        "recovery_scales": recovery_scales,
        "rollout_wall_seconds": float(time.perf_counter() - rollout_started),
        "policy_act_latency_ms": latency_summary_ms(policy_act_seconds),
        "environment_step_latency_ms": latency_summary_ms(environment_step_seconds),
        "validation_task_state": (
            validation_task_state.astype(float).tolist()
            if validation_task_state is not None else None
        ),
        "validation_final_ee_distance": validation_final_ee_distance,
        "frames": frames,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ControlVLA on RLBench.")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--variations", type=int, nargs="+", default=None)
    parser.add_argument("--protocol-manifest", default=None)
    parser.add_argument("--split", choices=["validation", "sealed_test"], default="validation")
    parser.add_argument("--episodes-per-variation", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--display", dest="headless", action="store_false")
    parser.add_argument("--use-wrist", action="store_true", default=True)
    parser.add_argument("--no-wrist", dest="use_wrist", action="store_false")
    parser.add_argument(
        "--use-point-cloud", action="store_true",
        help="send standard front+wrist RGB-D point clouds to the policy server",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=12710)
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--results-json", default=str(RESULTS_ROOT / "rlbench_eval.json"))
    parser.add_argument("--seed-base", "--seed", dest="seed_base", type=int, default=None)
    parser.add_argument(
        "--state-bank-root",
        type=Path,
        default=None,
        help="optional frozen evaluator-only RLBench task-state bank",
    )
    parser.add_argument(
        "--environment-step-timeout-seconds",
        type=float,
        default=None,
        help=(
            "Optional conservative wall-time guard for one RLBench planning action. "
            "A timeout is recorded as an episode error/failure and is not retried."
        ),
    )
    return parser.parse_args()


def build_payload(plan: dict, results: list[dict], timeout_seconds: Optional[float]) -> dict:
    task_rates = {}
    for name in plan["tasks"]:
        selected = [item for item in results if item["task"] == name]
        task_rates[name] = float(np.mean([item["success"] for item in selected])) if selected else 0.0
    expected = sum(len(plan["task_variations"][name]) for name in plan["tasks"]) * plan["episodes"]
    return {
        "benchmark": "rlbench",
        "action_mode": ACTION_MODE_NAME,
        "action_dim": ACTION_DIM,
        "protocol": plan["protocol"],
        "protocol_manifest": plan["protocol_manifest"],
        "split": plan["split"],
        "task_variations": plan["task_variations"],
        "seed_base": plan["seed_base"],
        "episodes_per_task": plan["episodes"],
        "max_steps": plan["max_steps"],
        "environment_step_timeout_seconds": timeout_seconds,
        "completed_rollouts": len(results),
        "expected_rollouts": expected,
        "evaluation_complete": len(results) == expected,
        "overall_mean_success_rate": float(np.mean([item["success"] for item in results])) if results else 0.0,
        "per_task_success_rate": task_rates,
        "rollouts": results,
    }


def write_payload_atomic(output: Path, payload: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(output)


def main() -> None:
    args = parse_args()
    plan = resolve_evaluation_plan(args)
    add_upstream_to_path()
    from rlbench.action_modes.action_mode import MoveArmThenGripper
    from rlbench.action_modes.arm_action_modes import EndEffectorPoseViaPlanning
    from rlbench.action_modes.gripper_action_modes import Discrete
    from rlbench.environment import Environment

    random.seed(plan["seed_base"])
    np.random.seed(plan["seed_base"])
    action_mode = MoveArmThenGripper(EndEffectorPoseViaPlanning(absolute_mode=True), Discrete())
    environment = Environment(
        action_mode,
        obs_config=make_observation_config(args.image_size, args.use_point_cloud),
        headless=args.headless,
    )
    environment.launch()
    client = PolicyClient(args.host, args.port)
    client.connect()
    ping = client.ping()
    if int(ping.get("action_dim", ACTION_DIM)) != ACTION_DIM:
        raise RuntimeError(f"policy action_dim must be {ACTION_DIM}; received {ping}")
    results, video_dir = [], Path(args.video_dir) if args.video_dir else None
    output = Path(args.results_json)
    try:
        for name in plan["tasks"]:
            env = environment.get_task(task_class(name))
            for variation in plan["task_variations"][name]:
                for episode in range(plan["episodes"]):
                    result = run_one_rollout(
                        env, client, name, variation, plan["max_steps"], args.use_wrist,
                        record_video=video_dir is not None and episode < 2,
                        episode_seed=plan["seed_base"] + episode,
                        use_point_cloud=args.use_point_cloud,
                        record_validation_diagnostics=plan["split"] == "validation",
                        state_bank_root=args.state_bank_root,
                        environment_step_timeout_seconds=args.environment_step_timeout_seconds,
                    )
                    frames = result.pop("frames")
                    results.append(result)
                    # Journal every terminal rollout so a later simulator crash or
                    # host restart cannot erase completed fixed-seed evidence.
                    write_payload_atomic(output, build_payload(
                        plan, results, args.environment_step_timeout_seconds
                    ))
                    if video_dir is not None and frames:
                        video_dir.mkdir(parents=True, exist_ok=True)
                        outcome = "success" if result["success"] else "fail"
                        imageio.mimsave(video_dir / f"{name}_v{variation}_e{episode}_{outcome}.mp4", frames, fps=20)
                    print(
                        f"[eval] {name} v{variation} e{episode}: "
                        f"{'SUCCESS' if result['success'] else 'fail'} {result.get('error') or ''}",
                        flush=True,
                    )
    finally:
        client.close()
        environment.shutdown()
    payload = build_payload(plan, results, args.environment_step_timeout_seconds)
    write_payload_atomic(output, payload)
    print(f"[eval] overall={payload['overall_mean_success_rate']:.3f}; wrote {output}", flush=True)


if __name__ == "__main__":
    main()
