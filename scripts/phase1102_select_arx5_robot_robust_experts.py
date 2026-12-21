#!/usr/bin/env python3
"""Evaluate existing ARX5 experts by worst robot-ID validation performance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


KEY = "joint_0.08_gripper_0.002"
LEGACY_TASKS = {
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
}


def candidate_rows(root: Path, task: str) -> list[dict]:
    source = (
        root / "results/phase55_eiwam_task_expert_selection/selection.json"
        if task in LEGACY_TASKS
        else root / "results/phase72_eiwam_full_arx5_selection/selection.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    rows = payload["tasks"][task].get("candidates", [])
    if not rows:
        raise ValueError(f"no candidates recorded for {task} in {source}")
    return rows


def output_name(task: str, row: dict) -> str:
    digest = hashlib.sha256(
        (row["adapter"] + "|" + str(row.get("gripper_calibration"))).encode()
    ).hexdigest()[:12]
    return f"{task}__{digest}"


def evaluate(root: Path, out: Path, task: str, row: dict, python: str) -> dict:
    stem = output_name(task, row)
    result_path = out / f"{stem}.json"
    log_path = out / f"{stem}.log"
    command = [
        python,
        "scripts/evaluate_eiwam_arx5.py",
        "--manifest",
        "manifests/robochallenge_arx5_eiwam_v4_7tasks.json",
        "--base-checkpoint",
        "results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt",
        "--adapter-checkpoint",
        row["adapter"],
        "--feature-cache-root",
        "data/robochallenge_arx5_phase52_visual_cache",
        "--split",
        "val",
        "--tasks",
        task,
        "--anchor-weights",
        "1.0",
        "--state-mode",
        "calibrated-derived",
        "--batch-size",
        "128",
        "--workers",
        "0",
        "--max-windows",
        "4096",
        "--deployment-only",
        "--max-joint-step-sweep",
        "0.08",
        "--joint-thresholds",
        "0.05",
        "0.08",
        "--gripper-thresholds",
        "0.001",
        "0.002",
        "--output",
        str(result_path),
    ]
    calibration = row.get("gripper_calibration")
    if calibration:
        command.extend(["--gripper-calibration", calibration])
    environment = os.environ.copy()
    environment["PYTHONPATH"] = "src"
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(
            command,
            cwd=root,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))["results"]["1.0"]
    overall = result["offline_replay_proxy"][KEY]
    per_robot = {
        robot: values[KEY]
        for robot, values in result["offline_replay_proxy_by_robot"].items()
    }
    episode_rates = [value["episode_95pct_first_step_pass_rate"] for value in per_robot.values()]
    window_rates = [value["first_step_window_pass_rate"] for value in per_robot.values()]
    return {
        "task": task,
        "name": row["name"],
        "adapter": row["adapter"],
        "gripper_calibration": calibration,
        "result": str(result_path.relative_to(root)),
        "overall_episode_pass": overall["episode_95pct_first_step_pass_rate"],
        "overall_window_pass": overall["first_step_window_pass_rate"],
        "worst_robot_episode_pass": min(episode_rates),
        "worst_robot_window_pass": min(window_rates),
        "per_robot": per_robot,
    }


def rank_key(row: dict) -> tuple[float, ...]:
    return (
        row["worst_robot_episode_pass"],
        row["worst_robot_window_pass"],
        row["overall_episode_pass"],
        row["overall_window_pass"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["wipe_the_table", "pick_out_the_green_blocks", "water_the_flowers", "hang_the_cup"],
    )
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--python", default="/root/miniconda3/envs/libero/bin/python")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase1102_arx5_robot_robust_candidate_selection"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (task, row)
        for task in args.tasks
        for row in candidate_rows(root, task)
    ]
    completed = []
    failures = []
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        futures = {
            pool.submit(evaluate, root, out, task, row, args.python): (task, row)
            for task, row in jobs
        }
        for future in as_completed(futures):
            task, row = futures[future]
            try:
                completed.append(future.result())
                print(f"DONE {task} {row['name']}", flush=True)
            except Exception as error:
                failures.append({"task": task, "name": row["name"], "error": repr(error)})
                print(f"FAIL {task} {row['name']}: {error}", flush=True)
    ranking = {}
    for task in args.tasks:
        rows = sorted(
            (row for row in completed if row["task"] == task),
            key=rank_key,
            reverse=True,
        )
        ranking[task] = rows
    summary = {
        "schema": "sparseroute-wam.phase1102-arx5-robot-robust-selection.v1",
        "selection_split": "val",
        "official_real_robot_results_used": False,
        "selection_rule": "maximize worst-robot episode pass, then worst-robot window pass, then overall episode/window pass",
        "threshold": {"joint_radians": 0.08, "gripper_metres": 0.002},
        "ranking": ranking,
        "failures": failures,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({task: rows[:3] for task, rows in ranking.items()}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
