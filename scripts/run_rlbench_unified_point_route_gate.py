#!/usr/bin/env python3
"""Fixed-config, multi-task closed-loop gate for one learned PointRoute head."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


TASKS = ("pick_and_lift", "slide_cabinet_open", "close_fridge", "close_microwave")
SEEDS = tuple(range(730072, 730080))


def evaluate_one(args: argparse.Namespace, task: str, seed: int,
                 branch: str, ordinal: int) -> dict:
    out = (args.output_dir / branch / task / f"seed{seed}"
           if args.branch == "both" or branch == "wam" else
           args.output_dir / task / f"seed{seed}")
    summary_path = out / "summary.json"
    if not summary_path.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(Path(__file__).with_name("run_rlbench_learned_point_route_pilot.py")),
            "--adapter", str(args.adapter),
            "--point-route", str(args.point_route),
            "--out", str(out),
            "--task", task, "--seed", str(seed),
            "--port", str(args.port_base + ordinal),
            "--display", str(args.display_base + ordinal),
            "--route-horizon", "1", "--max-steps", str(args.max_steps),
            "--route-action-scale", "0.12",
            "--point-route-close-distance-m", str(args.close_distance_m),
            "--point-route-world-scale", "1.0",
            "--point-route-close-latch", "--use-all-checkpoint-tasks",
            "--split", args.split,
            *(["--wam-only"] if branch == "wam" else []),
            *(["--action-branch-gate", str(args.action_branch_gate)]
              if branch == "gated" else []),
        ]
        log = args.output_dir / f"{branch}_{task}_seed{seed}.log"
        with log.open("w") as handle:
            completed = subprocess.run(command, stdout=handle,
                                       stderr=subprocess.STDOUT, check=False)
        if completed.returncode:
            return {"task": task, "seed": seed, "branch": branch, "success": None,
                    "error": f"exit={completed.returncode}; see {log}"}
    report = json.loads(summary_path.read_text())
    if (report.get("task") != task or report.get("seed") != seed
            or report.get("max_steps") != args.max_steps
            or report.get("point_route_close_distance_m") != args.close_distance_m
            or report.get("split", "development_gate") != args.split
            or (branch != "gated" and report.get("model_branch", "point_route") !=
                ("frozen_wam_action" if branch == "wam" else "point_route"))
            or (branch == "gated" and
                Path(report.get("action_branch_gate", "")).resolve() !=
                args.action_branch_gate.resolve())
            or report.get("use_all_checkpoint_tasks") is not True
            or Path(report.get("point_route", "")).resolve() != args.point_route.resolve()
            or report.get("teacher_at_inference") is not False
            or report.get("hand_authored_geometry_route") is not False
            or report.get("official_validation_used") is not
            (args.split == "independent_validation")
            or report.get("sealed_test_used") is not False):
        raise ValueError(f"result violates unified fixed-config gate: {summary_path}")
    return {"task": task, "seed": seed, "branch": branch,
            "success": bool(report["success"]),
            "steps": int(report["steps"]), "error": report.get("error"),
            "source": str(summary_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--point-route", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--port-base", type=int, default=19000)
    parser.add_argument("--display-base", type=int, default=250)
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--split", choices=("development_gate", "train",
                                            "independent_validation"),
                        default="development_gate")
    parser.add_argument("--seed", type=int, action="append", default=None)
    parser.add_argument("--max-steps", type=int, choices=(100, 200, 400),
                        default=400)
    parser.add_argument("--close-distance-m", type=float, default=0.008)
    parser.add_argument("--branch", choices=("point", "wam", "both", "gated"),
                        default="point")
    parser.add_argument("--action-branch-gate", type=Path, default=None)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 6:
        raise ValueError("workers must be in [1, 6]")
    if not 0 <= args.close_distance_m <= 0.1:
        raise ValueError("close distance must be in [0, 0.1] m")
    tasks = tuple(args.task) if args.task else TASKS
    seeds = (tuple(args.seed) if args.seed else
             tuple(range(730080, 730090)) if args.split == "independent_validation"
             else SEEDS)
    if len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError("tasks must be unique members of the fixed gate")
    if (len(set(seeds)) != len(seeds) or not seeds
            or (args.split == "train" and not all(730000 <= s <= 730063 for s in seeds))
            or (args.split == "development_gate" and not all(s in SEEDS for s in seeds))
            or (args.split == "independent_validation"
                and not all(730080 <= s <= 730089 for s in seeds))):
        raise ValueError("seeds must be unique and belong to the declared split")
    if (args.branch == "gated") != (args.action_branch_gate is not None):
        raise ValueError("learned gated evaluation requires exactly one gate checkpoint")
    if args.split == "independent_validation" and args.branch != "gated":
        raise ValueError("reserved validation is only allowed for the frozen gate")
    for path in (args.adapter, args.point_route):
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.action_branch_gate is not None and not args.action_branch_gate.is_file():
        raise FileNotFoundError(args.action_branch_gate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    branches = ("point", "wam") if args.branch == "both" else (args.branch,)
    jobs = [(task, seed, branch, index)
            for index, (task, seed, branch) in enumerate(
                (task, seed, branch) for seed in seeds for task in tasks
                for branch in branches
    )]
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate_one, args, *job): job for job in jobs}
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(json.dumps({"completed": len(rows), "total": len(jobs),
                              **row}), flush=True)
    per_task = {}
    for task in tasks:
        per_task[task] = {}
        for branch in branches:
            task_rows = [row for row in rows if row["task"] == task
                         and row["branch"] == branch]
            successes = sum(row["success"] is True for row in task_rows)
            per_task[task][branch] = {
                "successes": successes, "trials": len(task_rows),
                "errors": sum(row["success"] is None for row in task_rows),
            }
    payload = {
        "schema": "sparseroute-wam.rlbench-unified-point-route-gate.v1",
        "point_route": str(args.point_route.resolve()),
        "adapter": str(args.adapter.resolve()),
        "policy": ("two candidate branches for train-only reward collection"
                   if args.branch == "both" else
                   "one fixed branch for every selected task"),
        "runtime_configuration": {"route_horizon": 1,
                                  "route_action_scale": 0.12,
                                  "point_route_close_distance_m": args.close_distance_m,
                                  "point_route_close_latch": True,
                                  "point_route_world_scale": 1.0,
                                  "max_steps": args.max_steps},
        "split": args.split,
        "seeds": list(seeds),
        "branches": list(branches),
        "official_validation_used": args.split == "independent_validation",
        "sealed_test_used": False,
        "per_task": per_task,
        "successes": sum(row["success"] is True for row in rows),
        "trials": len(rows),
        "errors": sum(row["success"] is None for row in rows),
        "rollouts": sorted(rows, key=lambda row: (row["task"], row["seed"], row["branch"])),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"per_task": per_task, "successes": payload["successes"],
                      "trials": payload["trials"], "errors": payload["errors"]}),
          flush=True)


if __name__ == "__main__":
    main()
