#!/usr/bin/env python3
"""Evaluate the observed pre-close reach gate on two hard heldout seeds."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
OUT = ROOT / "results/phase267_rlbench_slide_v3_seeds87_88"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
ADAPTER = ROOT / "results/phase220_rlbench_strict80_adapter/r32_t128_phase/adapter_best.pt"
TRAJECTORY_ROOT = ROOT / "data/rlbench_mt15_rgbd_pilot"
TASKS = (
    "slide_cabinet_open",
)
SEEDS = (730087, 730088)
PARALLEL = 2
PORT_BASE = 18020
DISPLAY_BASE = 1510


def result_path(task: str, seed: int) -> Path:
    return OUT / "trainheldout" / f"{task}_seed{seed}" / f"{task}.json"


def valid(path: Path) -> bool:
    try:
        rows = json.loads(path.read_text()).get("rollouts", [])
        return len(rows) == 1 and rows[0].get("error") is None
    except (OSError, json.JSONDecodeError):
        return False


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
    if task != "reach_target":
        command += [
            "--trajectory-route-root", str(TRAJECTORY_ROOT),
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
    if task == "close_box":
        command += ["--trajectory-route-rank", "1"]
    if task == "take_umbrella_out_of_umbrella_stand":
        command += [
            "--trajectory-route-contact-dwells",
            "--trajectory-route-umbrella-grasp-alignment",
            "--trajectory-route-umbrella-attachment-retry",
        ]
    if task == "unplug_charger":
        command += ["--trajectory-route-contact-dwells"]
    if task == "slide_cabinet_open":
        command += [
            "--trajectory-route-contact-dwells",
            "--trajectory-route-slide-handle-alignment",
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
            "--trajectory-route-slide-preclose-reach-gate", "0.012",
        ]
    if task == "open_fridge":
        command += ["--trajectory-route-open-fridge-alignment"]
    return command


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    variation = 1 if task == "slide_cabinet_open" else 0
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", task, "--variations", str(variation),
        "--episodes-per-variation", "1", "--seed-base", str(seed),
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


def terminate(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 10.0
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360.0
    while time.monotonic() < deadline:
        ready = 0
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(log.read_text(errors="replace"))
            if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
                ready += 1
        if ready == len(processes):
            return
        time.sleep(1.0)
    raise TimeoutError("champion policies did not become ready")


def evaluate_batch(jobs: list[tuple[str, int]], batch_index: int) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    policies: list[subprocess.Popen] = []
    policy_handles = []
    policy_logs: list[Path] = []
    evaluations: list[tuple[str, int, subprocess.Popen]] = []
    eval_handles = []
    try:
        active = [(task, seed) for task, seed in jobs if not valid(result_path(task, seed))]
        for slot, (task, seed) in enumerate(active):
            log = OUT / "policy_logs" / f"batch{batch_index}_{task}_seed{seed}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = log.open("wb", buffering=0)
            policy_handles.append(handle)
            policy_logs.append(log)
            policies.append(subprocess.Popen(
                policy_command(task, PORT_BASE + slot), cwd=ROOT, env=environment,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
        if not active:
            return
        wait_ready(policies, policy_logs)
        for slot, (task, seed) in enumerate(active):
            shard = result_path(task, seed).parent
            (shard / "videos").mkdir(parents=True, exist_ok=True)
            handle = (shard / "evaluator.log").open("wb", buffering=0)
            eval_handles.append(handle)
            evaluations.append((task, seed, subprocess.Popen(
                ["bash", "-lc", evaluation_shell(
                    task, seed, PORT_BASE + slot, DISPLAY_BASE + slot, shard
                )],
                cwd=RL_ROOT, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )))
        failures = [
            (task, seed, process.wait()) for task, seed, process in evaluations
        ]
        failures = [item for item in failures if item[2] != 0]
        if failures:
            raise RuntimeError(f"champion evaluations failed: {failures}")
    finally:
        terminate(policies)
        for handle in policy_handles + eval_handles:
            handle.close()


def summarize() -> None:
    per_task = {}
    total_success = 0
    for task in TASKS:
        rows = []
        for seed in SEEDS:
            rows.extend(json.loads(result_path(task, seed).read_text())["rollouts"])
        successes = sum(bool(row["success"]) for row in rows)
        total_success += successes
        per_task[task] = {"successes": successes, "trials": len(rows), "rate": successes / len(rows)}
    summary = {
        "schema": "sparseroute-wam.rlbench-phase267-slide-v3-seeds87-88.v1",
        "selection_split": "trainheldout",
        "training_demo_seeds": [730000, 730079],
        "rollout_seeds": list(SEEDS),
        "validation_used": False,
        "sealed_test_used": False,
        "adapter": str(ADAPTER),
        "successes": total_success,
        "trials": len(TASKS) * len(SEEDS),
        "macro_success_rate": sum(x["rate"] for x in per_task.values()) / len(per_task),
        "per_task": per_task,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    jobs = [(task, seed) for task in TASKS for seed in SEEDS]
    for start in range(0, len(jobs), PARALLEL):
        evaluate_batch(jobs[start : start + PARALLEL], start // PARALLEL)
    incomplete = [(task, seed) for task, seed in jobs if not valid(result_path(task, seed))]
    if incomplete:
        raise RuntimeError(f"incomplete or infrastructure-error trials: {incomplete}")
    summarize()


if __name__ == "__main__":
    main()
