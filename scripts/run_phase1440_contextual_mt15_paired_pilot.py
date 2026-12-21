#!/usr/bin/env python3
"""Small gate-seed closed-loop pilot for a frozen-body EI-WAM adapter."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner
TASKS = ("reach_target", "close_box")
PILOT_TASKS = tuple(runner.TASKS)
DEFAULT_SEEDS = (730072, 730074)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--onpolicy-route-gate-checkpoint", type=Path, default=None)
    parser.add_argument("--waypoint-action-mixer-checkpoint", type=Path, default=None)
    parser.add_argument("--contact-goal-adapter-checkpoint", type=Path, default=None)
    parser.add_argument("--wrist-contact-gate-checkpoint", type=Path, default=None)
    parser.add_argument("--wrist-contact-gate-threshold", type=float, default=0.9)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port-base", type=int, default=50520)
    parser.add_argument("--display-base", type=int, default=9920)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--seed-split", choices=("gate", "selection"), default="gate")
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--chunk-exec-steps", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    parser.add_argument("--pose-recenter-history", action="store_true")
    parser.add_argument("--pose-recenter-last-target", action="store_true")
    parser.add_argument("--pose-recenter-max-m", type=float, default=0.005)
    parser.add_argument("--centered-target-head", type=Path, default=None)
    parser.add_argument("--centered-target-weight", type=float, default=0.5)
    parser.add_argument("--sim-image-size", type=int, default=64)
    parser.add_argument("--observation-image-size", type=int, default=None)
    parser.add_argument("--compute-threads", type=int, default=1)
    args = parser.parse_args()
    seed_start, seed_end = ((730072, 730079) if args.seed_split == "gate"
                            else (730064, 730071))
    if not args.seeds or any(not seed_start <= seed <= seed_end for seed in args.seeds):
        raise ValueError(f"pilot seeds must stay in the {args.seed_split} split "
                         f"{seed_start}..{seed_end}")
    if not args.tasks or any(task not in PILOT_TASKS for task in args.tasks):
        raise ValueError("pilot tasks must belong to the RLBench MT15 vocabulary")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    if args.onpolicy_route_gate_checkpoint is not None and not args.onpolicy_route_gate_checkpoint.is_file():
        raise FileNotFoundError(args.onpolicy_route_gate_checkpoint)
    if args.waypoint_action_mixer_checkpoint is not None and not args.waypoint_action_mixer_checkpoint.is_file():
        raise FileNotFoundError(args.waypoint_action_mixer_checkpoint)
    if args.contact_goal_adapter_checkpoint is not None and not args.contact_goal_adapter_checkpoint.is_file():
        raise FileNotFoundError(args.contact_goal_adapter_checkpoint)
    if args.wrist_contact_gate_checkpoint is not None and not args.wrist_contact_gate_checkpoint.is_file():
        raise FileNotFoundError(args.wrist_contact_gate_checkpoint)
    if args.compute_threads < 1:
        raise ValueError("compute threads must be positive")
    if not 0.0 <= args.anchor_weight <= 1.0:
        raise ValueError("anchor weight must be in [0, 1]")
    if args.pose_recenter_history and args.pose_recenter_last_target:
        raise ValueError("pose recenter references are mutually exclusive")
    if (args.pose_recenter_history or args.pose_recenter_last_target) and args.pose_recenter_max_m <= 0:
        raise ValueError("pose recenter correction limit must be positive")
    if args.centered_target_head is not None and (
        not args.centered_target_head.is_file()
        or args.pose_recenter_history or args.pose_recenter_last_target
        or not 0.0 < args.centered_target_weight <= 1.0
    ):
        raise ValueError("centered target requires a valid head and exclusive blend")
    if args.sim_image_size not in (64, 128) or (
        args.observation_image_size is not None
        and args.observation_image_size != args.sim_image_size
    ):
        raise ValueError("sim and observation image sizes must match at 64 or 128")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.compute_threads)
    original_policy_command = runner.policy_command

    def policy_command(adapter: Path, port: int) -> list[str]:
        command = original_policy_command(adapter, port)
        index = command.index("--chunk-exec-steps")
        command[index + 1] = str(args.chunk_exec_steps)
        anchor_index = command.index("--anchor-weight")
        command[anchor_index + 1] = str(args.anchor_weight)
        if args.observation_image_size is not None:
            command.extend(("--observation-image-size", str(args.observation_image_size)))
        if args.pose_recenter_history:
            command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_feedback_candidate.py")
            command.extend(("--pose-recenter-history", "--pose-recenter-max-m",
                            str(args.pose_recenter_max_m)))
        if args.pose_recenter_last_target:
            command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_last_target_candidate.py")
            command.extend(("--pose-recenter-last-target", "--pose-recenter-max-m",
                            str(args.pose_recenter_max_m)))
        if args.centered_target_head is not None:
            command[2] = str(runner.ROOT / "scripts/run_eiwam_rlbench_centered_target_candidate.py")
            command.extend(("--centered-target-head", str(args.centered_target_head.resolve()),
                            "--centered-target-weight", str(args.centered_target_weight)))
        if args.onpolicy_route_gate_checkpoint is not None:
            command.extend(("--onpolicy-route-gate-checkpoint",
                            str(args.onpolicy_route_gate_checkpoint.resolve())))
        if args.waypoint_action_mixer_checkpoint is not None:
            command.extend(("--waypoint-action-mixer-checkpoint",
                            str(args.waypoint_action_mixer_checkpoint.resolve())))
        if args.contact_goal_adapter_checkpoint is not None:
            command.extend(("--contact-goal-adapter-checkpoint",
                            str(args.contact_goal_adapter_checkpoint.resolve())))
        if args.wrist_contact_gate_checkpoint is not None:
            command.extend(("--wrist-contact-gate-checkpoint",
                            str(args.wrist_contact_gate_checkpoint.resolve()),
                            "--wrist-contact-gate-threshold",
                            str(args.wrist_contact_gate_threshold)))
        return command

    runner.policy_command = policy_command
    runner.EVALUATION_IMAGE_SIZE = args.sim_image_size
    runner.POLICY_METADATA_EXTRA = {
        **runner.POLICY_METADATA_EXTRA,
        "train_only_learned_onpolicy_gate_enabled": args.onpolicy_route_gate_checkpoint is not None,
        "train_only_learned_waypoint_action_mixer_enabled": args.waypoint_action_mixer_checkpoint is not None,
        "train_only_learned_contact_goal_adapter_enabled": args.contact_goal_adapter_checkpoint is not None,
        "train_only_learned_wrist_contact_gate_enabled": args.wrist_contact_gate_checkpoint is not None,
        "shared_centered_target_head_enabled": args.centered_target_head is not None,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(task, seed) for task in args.tasks for seed in args.seeds]
    runner.evaluate_batch(
        jobs, 0, args.adapter.resolve(), args.out.resolve(),
        args.port_base, args.display_base,
    )
    per_task = {}
    for task in args.tasks:
        rows = []
        for seed in args.seeds:
            path = runner.result_path(args.out, task, seed)
            if not runner.valid(path):
                raise RuntimeError(f"incomplete paired pilot: {path}")
            rows.extend(json.loads(path.read_text())["rollouts"])
        per_task[task] = {
            "successes": sum(bool(row["success"]) for row in rows),
            "trials": len(rows),
            "errors": sum(row.get("error") is not None for row in rows),
            "initial_observation_fingerprints": [
                row.get("initial_observation_fingerprint") for row in rows
            ],
        }
    summary = {
        "schema": "sparseroute-wam.rlbench-mt15-split-seed-paired-pilot.v1",
        "seed_split": args.seed_split,
        "offline_selection_used": args.seed_split == "selection",
        "tasks": list(args.tasks), "seeds": list(args.seeds), "per_task": per_task,
        "adapter": str(args.adapter.resolve()),
        "onpolicy_route_gate_checkpoint": (
            str(args.onpolicy_route_gate_checkpoint.resolve())
            if args.onpolicy_route_gate_checkpoint is not None else None
        ),
        "contact_goal_adapter_checkpoint": (
            str(args.contact_goal_adapter_checkpoint.resolve())
            if args.contact_goal_adapter_checkpoint is not None else None
        ),
        "wrist_contact_gate_checkpoint": (
            str(args.wrist_contact_gate_checkpoint.resolve())
            if args.wrist_contact_gate_checkpoint is not None else None
        ),
        "chunk_exec_steps": args.chunk_exec_steps,
        "anchor_weight": args.anchor_weight,
        "pose_recenter_history": args.pose_recenter_history,
        "pose_recenter_last_target": args.pose_recenter_last_target,
        "pose_recenter_max_m": args.pose_recenter_max_m if (
            args.pose_recenter_history or args.pose_recenter_last_target
        ) else None,
        "centered_target_head": str(args.centered_target_head.resolve()) if (
            args.centered_target_head is not None
        ) else None,
        "centered_target_weight": args.centered_target_weight if (
            args.centered_target_head is not None
        ) else None,
        "sim_image_size": args.sim_image_size,
        "observation_image_size": args.observation_image_size or 64,
        "compute_threads": args.compute_threads,
        "trajectory_route_enabled": False,
        "task_specific_corrections_enabled": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
