#!/usr/bin/env python3
"""Launch one official EI-WAM worker for every submitted ARX5 task."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--submission",
        type=Path,
        default=Path("results/official_submission.json"),
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"),
    )
    parser.add_argument(
        "--adapter-checkpoint",
        type=Path,
        default=Path(
            "results/phase54_eiwam_arx5_full_sweep_selection/adapter_selected.pt"
        ),
    )
    parser.add_argument(
        "--task-adapter-map",
        type=Path,
        default=None,
        help=(
            "Optional JSON object mapping each RoboChallenge task to its routed "
            "adapter checkpoint. Unlisted tasks use --adapter-checkpoint."
        ),
    )
    parser.add_argument(
        "--task-calibration-map",
        type=Path,
        default=None,
        help="Optional JSON object mapping each task to its train-fitted calibration.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/robochallenge_arx5_eiwam_v1.json"),
    )
    parser.add_argument("--logs", type=Path, default=Path("results/official_logs"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("ROBOCHALLENGE_USER_TOKEN")
    if not token:
        parser.error("ROBOCHALLENGE_USER_TOKEN is required")
    payload = json.loads(args.submission.read_text(encoding="utf-8"))
    submissions = payload.get("submissions", [])
    if not submissions:
        raise RuntimeError("submission record contains no tasks")
    unresolved = [row.get("task") for row in submissions if not row.get("run_id")]
    if unresolved:
        raise RuntimeError(
            "submission record lacks Job Collection Run IDs for: " f"{unresolved}"
        )
    task_adapter_map: dict[str, Path] = {}
    if args.task_adapter_map is not None:
        raw_map = json.loads(args.task_adapter_map.read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            raise TypeError("task adapter map must be a JSON object")
        task_adapter_map = {
            str(task): Path(str(checkpoint)) for task, checkpoint in raw_map.items()
        }
    task_calibration_map: dict[str, Path] = {}
    if args.task_calibration_map is not None:
        raw_map = json.loads(args.task_calibration_map.read_text(encoding="utf-8"))
        if not isinstance(raw_map, dict):
            raise TypeError("task calibration map must be a JSON object")
        task_calibration_map = {
            str(task): Path(str(calibration))
            for task, calibration in raw_map.items()
            if calibration
        }

    for path in (args.base_checkpoint, args.adapter_checkpoint, args.manifest):
        if not path.is_file():
            raise FileNotFoundError(path)
    for task, path in task_adapter_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"routed adapter for {task}: {path}")
    for task, path in task_calibration_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"routed calibration for {task}: {path}")

    commands = []
    for row in submissions:
        task = str(row["task"])
        submission_id = str(row["submission_id"])
        job_collection_id = str(row["run_id"])
        adapter_checkpoint = task_adapter_map.get(task, args.adapter_checkpoint)
        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_eiwam_robochallenge.py"),
            "--base-checkpoint",
            str(args.base_checkpoint),
            "--adapter-checkpoint",
            str(adapter_checkpoint),
            "--manifest",
            str(args.manifest),
            "--task",
            task,
            "--run-id",
            job_collection_id,
            "--execution-horizon",
            "1",
            "--max-joint-step",
            "0.08",
        ]
        calibration = task_calibration_map.get(task)
        if calibration is not None:
            command.extend(["--gripper-calibration", str(calibration)])
        commands.append(
            (
                task,
                submission_id,
                job_collection_id,
                str(adapter_checkpoint),
                command,
            )
        )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "workers": [
                        {
                            "task": task,
                            "submission_id": submission_id,
                            "job_collection_id": job_collection_id,
                            "adapter_checkpoint": adapter_checkpoint,
                            "command": command,
                        }
                        for (
                            task,
                            submission_id,
                            job_collection_id,
                            adapter_checkpoint,
                            command,
                        ) in commands
                    ],
                },
                indent=2,
            )
        )
        return

    args.logs.mkdir(parents=True, exist_ok=True)
    processes = []
    handles = []
    try:
        for task, _, _, _, command in commands:
            environment = os.environ.copy()
            existing_pythonpath = environment.get("PYTHONPATH")
            environment["PYTHONPATH"] = (
                str(ROOT / "src")
                if not existing_pythonpath
                else str(ROOT / "src") + os.pathsep + existing_pythonpath
            )
            log = (args.logs / f"{task}.log").open("a", encoding="utf-8")
            handles.append(log)
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            processes.append((task, process))
        failures = []
        for task, process in processes:
            code = process.wait()
            if code:
                failures.append((task, code))
        if failures:
            raise SystemExit(f"official workers failed: {failures}")
    except BaseException:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
