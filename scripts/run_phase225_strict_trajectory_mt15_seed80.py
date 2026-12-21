#!/usr/bin/env python3
"""Strict train-only trajectory-route map on one MT15 heldout seed."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
OUT = ROOT / "results/phase225_rlbench_strict_trajectory_mt15_seed80"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
ADAPTER = ROOT / "results/phase220_rlbench_strict80_adapter/r32_t128_phase/adapter_best.pt"
TASKS = (
    "reach_target", "close_box", "close_microwave",
    "plug_charger_in_power_supply", "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand", "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open", "close_fridge", "pick_and_lift", "open_box",
    "open_microwave", "unplug_charger", "toilet_seat_up", "open_fridge",
)
TRAJECTORY_TASKS = {
    "close_box", "open_box", "open_fridge", "open_microwave",
    "pick_and_lift", "plug_charger_in_power_supply",
    "put_umbrella_in_umbrella_stand", "slide_cabinet_open",
    "toilet_seat_down", "toilet_seat_up", "unplug_charger",
}
SEED = 730080
PARALLEL = 5
PORT_BASE = 14800
DISPLAY_BASE = 1100


def terminate(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 10
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


def policy_command(task: str, port: int) -> list[str]:
    command = [
        str(PYTHON), "-u", str(ROOT / "scripts/run_eiwam_rlbench.py"),
        "--adapter-checkpoint", str(ADAPTER),
        "--rlbench-root", str(RL_ROOT), "--host", "127.0.0.1", "--port", str(port),
        "--anchor-weight", "1.0", "--chunk-exec-steps", "4",
        "--position-only-tasks", "reach_target",
        "--reach-target-calibration",
        str(ROOT / "results/phase79_reach_visual_calibration/calibration_v3.json"),
        "--reach-target-servo-weight", "1.0", "--reach-target-max-step", "0.04",
    ]
    if task in TRAJECTORY_TASKS:
        command += [
            "--trajectory-route-root", str(ROOT / "data/rlbench_mt15_rgbd_pilot"),
            "--trajectory-route-tasks", task,
            "--trajectory-route-max-train-episode-index", "79",
            "--trajectory-route-grid-size", "16",
            "--trajectory-route-lookahead", "4",
            "--trajectory-route-search-back", "2",
            "--trajectory-route-search-ahead", "16",
            "--trajectory-route-orientation-weight", "0.04",
            "--trajectory-route-gripper-mismatch", "0.03",
            "--trajectory-route-max-step", "0.04",
            "--trajectory-route-max-rotation", "0.20",
        ]
    return command


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        ready = 0
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(log.read_text(errors="replace"))
            if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
                ready += 1
        if ready == len(processes):
            return
        time.sleep(1)
    raise TimeoutError("trajectory policies did not become ready")


def evaluation_shell(task: str, port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    variation = 1 if task == "slide_cabinet_open" else 0
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", task, "--variations", str(variation),
        "--episodes-per-variation", "1", "--seed-base", str(SEED),
        "--max-steps", "400", "--image-size", "64", "--use-point-cloud",
        "--environment-step-timeout-seconds", "60", "--headless",
        "--host", "127.0.0.1", "--port", str(port),
        "--video-dir", str(shard / "videos"),
        "--results-json", str(shard / f"{task}.json"),
    ]
    return " && ".join((
        f"cd {q(str(RL_ROOT))}", "source env/activate_rlbench.sh",
        f"bash env/start_xorg_headless.sh {display}", f"export DISPLAY=:{display}",
        f"export XDG_RUNTIME_DIR={q(str(RL_ROOT / 'cache/xdg-runtime'))}",
        " ".join(q(part) for part in command),
    ))


def valid(path: Path) -> bool:
    try:
        rows = json.loads(path.read_text()).get("rollouts", [])
        return len(rows) == 1 and rows[0].get("error") is None
    except (OSError, json.JSONDecodeError):
        return False


def evaluate_batch(tasks: tuple[str, ...], batch_index: int) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    policies: list[subprocess.Popen] = []
    handles = []
    logs = []
    evaluations = []
    eval_handles = []
    try:
        for slot, task in enumerate(tasks):
            shard = OUT / "trainheldout" / f"{task}_seed{SEED}"
            result = shard / f"{task}.json"
            if valid(result):
                continue
            port = PORT_BASE + slot
            log = OUT / "policy_logs" / f"batch{batch_index}_{task}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = log.open("wb", buffering=0)
            handles.append(handle); logs.append(log)
            policies.append(subprocess.Popen(
                policy_command(task, port), cwd=ROOT, env=environment,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
        if not policies:
            return
        wait_ready(policies, logs)
        active_tasks = [task for task in tasks if not valid(
            OUT / "trainheldout" / f"{task}_seed{SEED}" / f"{task}.json"
        )]
        for slot, task in enumerate(active_tasks):
            shard = OUT / "trainheldout" / f"{task}_seed{SEED}"
            (shard / "videos").mkdir(parents=True, exist_ok=True)
            handle = (shard / "evaluator.log").open("wb", buffering=0)
            eval_handles.append(handle)
            evaluations.append((task, subprocess.Popen(
                ["bash", "-lc", evaluation_shell(
                    task, PORT_BASE + slot, DISPLAY_BASE + slot, shard
                )],
                cwd=RL_ROOT, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )))
        failures = [(task, process.wait()) for task, process in evaluations]
        failures = [(task, code) for task, code in failures if code != 0]
        if failures:
            raise RuntimeError(f"trajectory evaluations failed: {failures}")
    finally:
        terminate(policies)
        for handle in handles + eval_handles:
            handle.close()


def summarize() -> None:
    rows = []
    for path in sorted((OUT / "trainheldout").glob("*/*.json")):
        rows.extend(json.loads(path.read_text()).get("rollouts", []))
    summary = {
        "schema": "sparseroute-wam.rlbench-phase225-strict-trajectory-map.v1",
        "selection_split": "trainheldout",
        "training_demo_seeds": [730000, 730079],
        "rollout_seed": SEED,
        "validation_used": False,
        "sealed_test_used": False,
        "adapter": str(ADAPTER),
        "successes": sum(int(bool(row.get("success"))) for row in rows),
        "trials": len(rows),
        "per_task": {
            row["task"]: {
                "success": bool(row.get("success")),
                "steps": int(row.get("steps", 0)),
                "error": row.get("error"),
            }
            for row in rows
        },
    }
    if summary["trials"] != len(TASKS):
        raise RuntimeError(f"incomplete MT15 map: {summary['trials']}/{len(TASKS)}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = RL_ROOT / "cache/xdg-runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    os.chmod(runtime, 0o700)
    for start in range(0, len(TASKS), PARALLEL):
        evaluate_batch(TASKS[start:start + PARALLEL], start // PARALLEL)
    summarize()


if __name__ == "__main__":
    main()
