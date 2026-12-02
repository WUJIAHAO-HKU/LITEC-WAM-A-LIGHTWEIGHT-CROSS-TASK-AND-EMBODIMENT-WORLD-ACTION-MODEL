#!/usr/bin/env python3
"""Closed-loop diagnostic of one learned point route; no geometric teacher at inference."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--point-route", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--task", choices=(
        "pick_and_lift", "slide_cabinet_open", "close_fridge",
        "close_microwave", "toilet_seat_down",
    ), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--split", choices=("development_gate", "train",
                                            "independent_validation"),
                        default="development_gate")
    parser.add_argument("--wam-only", action="store_true",
                        help="Evaluate the same frozen WAM adapter without PointRoute.")
    parser.add_argument("--action-branch-gate", type=Path, default=None,
                        help="Train-reward learned sparse gate between WAM and PointRoute.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--display", type=int, required=True)
    parser.add_argument("--route-horizon", type=int, choices=(1, 4), default=4)
    parser.add_argument("--max-steps", type=int, choices=(100, 200, 400), default=400)
    parser.add_argument("--route-action-scale", type=float, default=1.0)
    parser.add_argument("--gripper-close-hold-steps", type=int, default=0)
    parser.add_argument("--point-route-diagnostic-interval", type=int, default=0)
    parser.add_argument("--save-point-route-diagnostics", action="store_true")
    parser.add_argument("--point-route-close-distance-m", type=float, default=0.0)
    parser.add_argument("--point-route-grid-size-override", type=int,
                        choices=(0, 16, 24, 32), default=0)
    parser.add_argument("--point-route-close-latch", action="store_true")
    parser.add_argument("--point-route-world-scale", type=float, default=1.0)
    parser.add_argument("--use-all-checkpoint-tasks", action="store_true",
                        help="Activate one PointRoute head for every task it was trained on.")
    parser.add_argument("--observation-size", type=int, choices=(64, 128, 256),
                        default=64)
    parser.add_argument("--record-highres-video-size", type=int,
                        choices=(0, 128, 256, 512), default=0)
    parser.add_argument("--record-highres-camera", choices=(
        "front", "overhead", "over_shoulder_left", "over_shoulder_right"
    ), default="front")
    args = parser.parse_args()
    if args.split == "development_gate" and not 730072 <= args.seed <= 730079:
        raise ValueError("development diagnostic seed must be in 72..79")
    if args.split == "train" and not 730000 <= args.seed <= 730063:
        raise ValueError("train-only policy-gate seed must be in 0..63")
    if (args.split == "independent_validation"
            and not 730080 <= args.seed <= 730089):
        raise ValueError("independent validation seed must be in 80..89")
    if not 0 < args.route_action_scale <= 1:
        raise ValueError("route-action-scale must be in (0, 1]")
    if not 0 <= args.gripper_close_hold_steps <= 20:
        raise ValueError("gripper close hold must be between 0 and 20 steps")
    if args.point_route_diagnostic_interval < 0:
        raise ValueError("point route diagnostic interval must be nonnegative")
    if args.save_point_route_diagnostics and args.point_route_diagnostic_interval < 1:
        raise ValueError("saving point diagnostics requires a positive interval")
    if not 0 <= args.point_route_close_distance_m <= 0.1:
        raise ValueError("point route close distance must be in [0, 0.1] m")
    if not 0 <= args.point_route_world_scale <= 1:
        raise ValueError("point route world scale must be in [0, 1]")
    for path in (args.adapter, args.point_route):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.action_branch_gate is not None:
        if (not args.action_branch_gate.is_file() or args.wam_only
                or not args.use_all_checkpoint_tasks):
            raise ValueError("learned branch gate requires one PointRoute and no manual task list")
    route_checkpoint = torch.load(args.point_route, map_location="cpu")
    point_route_active = (not args.wam_only
                          and args.task in route_checkpoint["enabled_tasks"])
    if args.action_branch_gate is not None:
        learned_gate = torch.load(args.action_branch_gate, map_location="cpu")
        task_index = route_checkpoint["tasks"].index(args.task)
        point_route_active = (float(learned_gate["route_logit_by_task"][task_index]) > 0)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    original = runner.policy_command

    def policy_command(adapter: Path, port: int) -> list[str]:
        if args.wam_only:
            return original(adapter, port) + [
                "--observation-image-size", str(args.observation_size),
            ]
        return original(adapter, port) + [
            "--keypose-route-checkpoint", str(args.point_route.resolve()),
            *(["--learned-action-branch-gate-checkpoint",
               str(args.action_branch_gate.resolve())]
              if args.action_branch_gate is not None else []),
            *([] if args.use_all_checkpoint_tasks else
              ["--keypose-route-tasks", "pick_and_lift", "slide_cabinet_open"]),
            "--keypose-route-window", "2",
            "--keypose-route-threshold", "1.0",
            "--keypose-route-min-step", "2",
            "--keypose-route-horizon", str(args.route_horizon),
            "--keypose-route-cooldown", "0",
            "--keypose-route-max-triggers", "0",
            "--keypose-route-limit-scale", "1.0",
            "--keypose-route-action-scale", str(args.route_action_scale),
            "--gripper-close-hold-steps", str(args.gripper_close_hold_steps),
            "--point-route-diagnostic-interval", str(args.point_route_diagnostic_interval),
            *(["--point-route-diagnostic-dir", str(args.out.resolve() / "diagnostics")]
              if args.save_point_route_diagnostics else []),
            "--point-route-close-distance-m", str(args.point_route_close_distance_m),
            "--point-route-grid-size-override", str(args.point_route_grid_size_override),
            "--point-route-world-scale", str(args.point_route_world_scale),
            "--observation-image-size", str(args.observation_size),
            *(["--point-route-close-latch"] if args.point_route_close_latch else []),
        ]

    runner.policy_command = policy_command
    original_evaluation_shell = runner.evaluation_shell

    def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
        command = original_evaluation_shell(task, seed, port, display, shard)
        old = "--max-steps 400"
        if command.count(old) != 1:
            raise ValueError("RLBench evaluator maximum-step command changed")
        command = command.replace(old, f"--max-steps {args.max_steps}")
        if args.record_highres_video_size:
            original_script = "controlvla_eval/run_rlbench_eval.py"
            if command.count(original_script) != 1:
                raise ValueError("RLBench evaluator script path changed")
            command = command.replace(
                original_script, "controlvla_eval/run_rlbench_eval_figure.py"
            )
            command += (" --record-highres-video-size "
                        + str(args.record_highres_video_size)
                        + " --record-highres-camera " + args.record_highres_camera)
        return command

    runner.evaluation_shell = evaluation_shell
    runner.EVALUATION_IMAGE_SIZE = args.observation_size
    output = args.out.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    runner.evaluate_batch([(args.task, args.seed)], 0, args.adapter.resolve(),
                          output, args.port, args.display)
    result = json.loads(runner.result_path(output, args.task, args.seed).read_text())
    rows = result["rollouts"]
    if len(rows) != 1 or rows[0]["seed"] != args.seed:
        raise ValueError("incomplete point-route diagnostic")
    report = {
        "schema": "sparseroute-wam.learned-point-route-pilot.v1",
        "task": args.task, "seed": args.seed, "success": bool(rows[0]["success"]),
        "split": args.split,
        "model_branch": ("point_route" if point_route_active else "frozen_wam_action"),
        "action_branch_gate": (str(args.action_branch_gate.resolve())
                               if args.action_branch_gate is not None else None),
        "steps": int(rows[0]["steps"]), "error": rows[0].get("error"),
        "action_diagnostics": rows[0].get("action_diagnostics"),
        "adapter": str(args.adapter.resolve()),
        "point_route": str(args.point_route.resolve()),
        "use_all_checkpoint_tasks": args.use_all_checkpoint_tasks,
        "route_horizon": args.route_horizon,
        "route_action_scale": args.route_action_scale,
        "gripper_close_hold_steps": args.gripper_close_hold_steps,
        "point_route_close_distance_m": args.point_route_close_distance_m,
        "point_route_grid_size_override": args.point_route_grid_size_override,
        "point_route_world_scale": args.point_route_world_scale,
        "observation_image_size": args.observation_size,
        "record_highres_video_size": args.record_highres_video_size,
        "record_highres_camera": args.record_highres_camera,
        "point_route_close_latch": args.point_route_close_latch,
        "point_route_diagnostics_saved": args.save_point_route_diagnostics,
        "max_steps": args.max_steps,
        "diagnostic_truncated": args.max_steps < 400,
        "teacher_at_inference": False, "hand_authored_geometry_route": False,
        "point_cloud_model_input": point_route_active,
        "frozen_wam_context_used": (
            point_route_active and int(route_checkpoint.get("world_context_dim", 0)) > 0
            and args.point_route_world_scale > 0
        ),
        "frozen_wam_action_generator_used": not point_route_active,
        "official_validation_used": args.split == "independent_validation",
        "sealed_test_used": False,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
