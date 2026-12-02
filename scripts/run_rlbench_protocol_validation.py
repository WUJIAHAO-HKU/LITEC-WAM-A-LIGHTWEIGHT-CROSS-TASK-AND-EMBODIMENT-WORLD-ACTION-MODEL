#!/usr/bin/env python3
"""Resumable project-protocol RLBench validation for the frozen pure EI-WAM.

This uses the simulator's task.success() outcome via the existing unmodified
RLBench evaluator. Validation seeds are read from the protocol manifest; sealed
test seeds and expert labels are not loaded. No trajectory or task correction
options are enabled in the policy command.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
from pathlib import Path

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner
ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
MANIFEST = ROOT / "manifests/rlbench_eiwam_mt15_v1.json"
FOCUS = ("open_box", "slide_cabinet_open", "close_box", "pick_and_lift",
         "toilet_seat_up")


def xvfb_pids(displays: range) -> list[int]:
    output = subprocess.check_output(["ps", "-eo", "pid=,args="], text=True)
    pattern = re.compile(r"(?:^|[\s/])Xvfb :(\d+)(?:\s|$)")
    return [int(line.strip().split(None, 1)[0]) for line in output.splitlines()
            if (match := pattern.search(line)) is not None
            and int(match.group(1)) in displays]


def summary(out: Path, adapter: Path, tasks: tuple[str, ...],
            seeds: tuple[int, ...], image_size: int) -> dict:
    per_task = {}
    for task in tasks:
        rows = []
        for seed in seeds:
            path = runner.result_path(out, task, seed)
            if runner.valid(path):
                rows.extend(json.loads(path.read_text())["rollouts"])
        successes = sum(bool(row["success"]) for row in rows)
        per_task[task] = {"successes": successes, "trials": len(rows),
                          "errors": sum(row.get("error") is not None for row in rows),
                          "success_rate": successes / len(rows) if rows else None}
    complete = all(row["trials"] == len(seeds) for row in per_task.values())
    payload = {
        "schema": "eiwam.rlbench-project-protocol-validation.v1",
        "protocol_manifest": str(MANIFEST),
        "protocol_manifest_sha256": runner.sha256(MANIFEST),
        "adapter": str(adapter.resolve()), "adapter_sha256": runner.sha256(adapter),
        "policy": "pure_eiwam_frame1_no_task_corrections",
        "evaluation": "upstream_rlbench_simulator_task_success",
        "image_size": image_size, "max_steps": 400, "sealed_test_used": False,
        "tasks": list(tasks), "validation_seeds": list(seeds),
        "complete": complete, "per_task": per_task,
        "macro_success_rate": (
            sum(row["success_rate"] for row in per_task.values()) / len(per_task)
            if complete else None),
    }
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "protocol_validation_summary.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, out / "protocol_validation_summary.json")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scope", choices=("smoke", "focus", "all"), default="focus")
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--port-base", type=int, default=52000)
    parser.add_argument("--display-base", type=int, default=10400)
    parser.add_argument("--image-size", type=int, choices=(64, 128), default=64)
    args = parser.parse_args()
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    if not 1 <= args.parallel <= 8:
        raise ValueError("parallel must be in [1,8] for the current GPU quota")
    manifest = json.loads(MANIFEST.read_text())
    bounds = manifest["selection_policy"]["seed_ranges"]["validation"]
    if bounds != [740000, 740024] or manifest["selection_policy"]["validation_rollouts_per_task"] != 25:
        raise ValueError("unexpected validation contract in protocol manifest")
    variations = manifest["variation_policy"]["task_variations"]
    if (set(variations) != set(runner.TASKS)
            or any(variations[task] != (1 if task == "slide_cabinet_open" else 0)
                   for task in runner.TASKS)):
        raise ValueError("runner variation map does not match protocol manifest")
    if xvfb_pids(range(args.display_base, args.display_base + args.parallel)):
        raise RuntimeError("reserved Xvfb display is already in use")
    tasks = (tuple(runner.TASKS) if args.scope == "all" else FOCUS)
    seeds = (tuple(range(bounds[0], bounds[1] + 1))
             if args.scope != "smoke" else (bounds[0],))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    jobs = [(task, seed) for seed in seeds for task in tasks]
    out = args.out.resolve()
    existing_summary = out / "protocol_validation_summary.json"
    if existing_summary.exists():
        previous = json.loads(existing_summary.read_text())
        if (previous.get("image_size") != args.image_size
                or previous.get("adapter_sha256") != runner.sha256(args.adapter)
                or previous.get("validation_seeds") != list(seeds)
                or previous.get("tasks") != list(tasks)):
            raise ValueError("resume output has a different checkpoint or evaluation contract")
    runner.EVALUATION_IMAGE_SIZE = args.image_size
    if args.image_size != 64:
        original_policy_command = runner.policy_command
        def highres_policy_command(adapter: Path, port: int) -> list[str]:
            return original_policy_command(adapter, port) + [
                "--observation-image-size", str(args.image_size)]
        runner.policy_command = highres_policy_command
    summary(out, args.adapter, tasks, seeds, args.image_size)
    def stop_reserved_displays(count: int) -> None:
        for pid in xvfb_pids(range(args.display_base, args.display_base + count)):
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    try:
        for batch_index in range(0, len(jobs), args.parallel):
            batch = jobs[batch_index:batch_index + args.parallel]
            batch_number = batch_index // args.parallel
            runner.evaluate_batch(batch, batch_number,
                                  args.adapter.resolve(), out,
                                  args.port_base + batch_number * args.parallel,
                                  args.display_base)
            result = summary(out, args.adapter, tasks, seeds, args.image_size)
            print(json.dumps({"completed_jobs": sum(row["trials"] for row in result["per_task"].values()),
                              "total_jobs": len(jobs), "per_task": result["per_task"]}),
                  flush=True)
            stop_reserved_displays(len(batch))
    finally:
        stop_reserved_displays(args.parallel)
    print(json.dumps(summary(out, args.adapter, tasks, seeds, args.image_size), indent=2), flush=True)


if __name__ == "__main__":
    main()
