#!/usr/bin/env python3
"""Paired train-heldout gate for observation-grounded PointRoute-v4 candidates."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
P154 = ROOT / "results/phase154_rlbench_progress_point_route_gate"
P159 = ROOT / "results/phase159_rlbench_observation_progress"
OUT = ROOT / "results/phase160_rlbench_observation_progress_gate"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
TASKS = ("open_box", "pick_and_lift", "plug_charger_in_power_supply")
SEEDS = (730080, 730081)
# Phase155 may run concurrently on ports 13600-13605 / displays 780-785.
# Keep the observation-progress gate isolated so a bind collision cannot be
# misreported as a policy failure.
PORT_BASE = 13800
DISPLAY_BASE = 800
PROGRESS_MAX_ADVANCE = 0.02
SPECS = (
    ("obs_progress_h4_l025", "progress_h4_r256", 4, 0.25),
    ("obs_progress_h4_l100", "progress_h4_r256", 4, 1.00),
    ("obs_progress_h8_l025", "progress_h8_r256", 8, 0.25),
    ("obs_progress_h8_l100", "progress_h8_r256", 8, 1.00),
    ("obs_motion_h4_l025", "motion_h4_r256", 4, 0.25),
    ("obs_motion_h4_l100", "motion_h4_r256", 4, 1.00),
    ("obs_motion_h8_l025", "motion_h8_r256", 8, 0.25),
    ("obs_motion_h8_l100", "motion_h8_r256", 8, 1.00),
)


def file_ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def wait_for_inputs() -> None:
    required = [P154 / "summary.json"]
    for _, checkpoint_name, _, _ in SPECS:
        required.extend((
            P159 / checkpoint_name / "summary.json",
            P159 / checkpoint_name / "route_best.pt",
        ))
    while not all(file_ready(path) for path in required):
        time.sleep(30)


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


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        ready = 0
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(f"policy server exited early: {log.read_text(errors='replace')}")
            if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
                ready += 1
        if ready == len(processes):
            return
        time.sleep(1)
    raise TimeoutError("PointRoute-v4 policy servers did not become ready")


def policy_command(checkpoint: Path, port: int, horizon: int, limit_scale: float) -> list[str]:
    return [
        str(PYTHON), "-u", str(ROOT / "scripts/run_eiwam_rlbench.py"),
        "--adapter-checkpoint", str(ROOT / "results/phase82_rlbench_query_spatial_full10k/adapter_best.pt"),
        "--rlbench-root", str(RL_ROOT), "--host", "127.0.0.1", "--port", str(port),
        "--anchor-weight", "1.0", "--chunk-exec-steps", "4",
        "--position-only-tasks", "reach_target",
        "--reach-target-calibration", str(ROOT / "results/phase79_reach_visual_calibration/calibration_v3.json"),
        "--reach-target-servo-weight", "1.0", "--reach-target-max-step", "0.04",
        "--keypose-route-checkpoint", str(checkpoint),
        "--keypose-route-tasks", *TASKS,
        "--keypose-route-window", "2", "--keypose-route-threshold", "1.0",
        "--keypose-route-min-step", "2", "--keypose-route-horizon", str(horizon),
        "--keypose-route-cooldown", "0", "--keypose-route-max-triggers", "0",
        "--keypose-route-limit-scale", str(limit_scale),
        "--keypose-route-action-scale", "1.0",
        "--keypose-route-progress-max-advance", str(PROGRESS_MAX_ADVANCE),
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", task, "--variations", "0", "--episodes-per-variation", "1",
        "--seed-base", str(seed), "--max-steps", "400", "--image-size", "64",
        "--use-point-cloud", "--environment-step-timeout-seconds", "60", "--headless",
        "--host", "127.0.0.1", "--port", str(port),
        "--video-dir", str(shard / "videos"),
        "--results-json", str(shard / f"{task}.json"),
    ]
    return " && ".join((
        f"cd {q(str(RL_ROOT))}",
        "source env/activate_rlbench.sh",
        f"bash env/start_xorg_headless.sh {display}",
        f"export DISPLAY=:{display}",
        f"export XDG_RUNTIME_DIR={q(str(RL_ROOT / 'cache/xdg-runtime'))}",
        " ".join(q(part) for part in command),
    ))


def evaluate_config(
    name: str,
    checkpoint_name: str,
    horizon: int,
    limit_scale: float,
    slot: int,
) -> None:
    destination = OUT / name
    checkpoint = P159 / checkpoint_name / "route_best.pt"
    port_base = PORT_BASE + slot * 6
    display_base = DISPLAY_BASE + slot * 6
    policy_dir = destination / "policy_logs"
    policy_dir.mkdir(parents=True, exist_ok=True)
    (destination / "trainheldout").mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}" + (
        f":{prior}" if prior else ""
    )
    processes = []
    handles = []
    logs = []
    try:
        for index in range(6):
            port = port_base + index
            log_path = policy_dir / f"port_{port}.log"
            handle = log_path.open("ab", buffering=0)
            handles.append(handle)
            process = subprocess.Popen(
                policy_command(checkpoint, port, horizon, limit_scale), cwd=ROOT,
                env=environment, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            logs.append(log_path)
            (policy_dir / f"port_{port}.pid").write_text(f"{process.pid}\n")
        wait_ready(processes, logs)
        evaluations = []
        evaluation_handles = []
        for task_index, task in enumerate(TASKS):
            for trial, seed in enumerate(SEEDS):
                index = task_index * 2 + trial
                shard = destination / "trainheldout" / f"{task}_seed{seed}"
                (shard / "videos").mkdir(parents=True, exist_ok=True)
                log = (shard / "evaluator.log").open("ab", buffering=0)
                evaluation_handles.append(log)
                process = subprocess.Popen(
                    ["bash", "-lc", evaluation_shell(
                        task, seed, port_base + index, display_base + index, shard
                    )],
                    cwd=RL_ROOT, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                evaluations.append((task, seed, process))
        failures = []
        for task, seed, process in evaluations:
            return_code = process.wait()
            if return_code != 0:
                failures.append((task, seed, return_code))
        for handle in evaluation_handles:
            handle.close()
        if failures:
            raise RuntimeError(f"RLBench evaluations failed: {failures}")
    finally:
        terminate(processes)
        for handle in handles:
            handle.close()


def summarize() -> None:
    prior = json.loads((P154 / "summary.json").read_text())
    prior_name = prior["selected"]
    configs = {"phase154_selected": prior["configs"][prior_name]}
    for name, checkpoint_name, horizon, limit_scale in SPECS:
        rows = []
        for path in sorted((OUT / name / "trainheldout").glob("*_seed*/*.json")):
            rows.extend(json.loads(path.read_text()).get("rollouts", []))
        per_task = {}
        for rollout in rows:
            row = per_task.setdefault(rollout["task"], {
                "successes": 0, "trials": 0, "errors": 0,
                "recoveries": 0, "steps": 0,
            })
            row["successes"] += int(bool(rollout.get("success")))
            row["trials"] += 1
            row["errors"] += int(bool(rollout.get("error")))
            row["recoveries"] += int(rollout.get("recovery_count", 0))
            row["steps"] += int(rollout.get("steps", 0))
        for row in per_task.values():
            row["success_rate"] = row["successes"] / row["trials"]
        progress_summary = json.loads((P159 / checkpoint_name / "summary.json").read_text())
        configs[name] = {
            "settings": {
                "progress_source": "observation", "schedule": "continuous",
                "window": 2, "threshold": 1.0, "min_step": 2,
                "cooldown": 0, "max_triggers": 0, "action_scale": 1.0,
                "limit_scale": limit_scale,
                "progress_max_advance": PROGRESS_MAX_ADVANCE,
            },
            "checkpoint": checkpoint_name, "horizon": horizon,
            "progress_macro_mae": progress_summary["best_macro_mae"],
            "per_task": per_task,
            "successes": sum(row["successes"] for row in per_task.values()),
            "trials": sum(row["trials"] for row in per_task.values()),
            "errors": sum(row["errors"] for row in per_task.values()),
            "recoveries": sum(row["recoveries"] for row in per_task.values()),
            "steps": sum(row["steps"] for row in per_task.values()),
        }
    if any(config["trials"] != 6 for config in configs.values()):
        raise RuntimeError(f"incomplete observation-progress gate: {configs}")
    selected = min(configs, key=lambda key: (
        -configs[key]["successes"], configs[key]["errors"],
        configs[key]["recoveries"], configs[key]["steps"],
        configs[key].get("progress_macro_mae", float("inf")),
    ))
    observation_names = [name for name in configs if name != "phase154_selected"]
    selected_observation = min(observation_names, key=lambda key: (
        -configs[key]["successes"], configs[key]["errors"],
        configs[key]["recoveries"], configs[key]["steps"],
        configs[key]["progress_macro_mae"],
    ))
    payload = {
        "schema": "sparseroute-wam.rlbench-phase160-observation-progress-gate.v1",
        "selection_split": "trainheldout",
        "train_seed_range": [730000, 730099],
        "training_demo_seeds": [730000, 730079],
        "paired_rollout_seeds": [730080, 730081],
        "validation_used": False, "sealed_test_used": False,
        "phase154_selected_name": prior_name,
        "configs": configs, "selected": selected,
        "selected_observation": selected_observation,
    }
    (OUT / "selected.txt").write_text(f"{selected}\n")
    (OUT / "selected_observation.txt").write_text(f"{selected_observation}\n")
    temporary = OUT / "summary.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, OUT / "summary.json")


def main() -> None:
    wait_for_inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "cache/xdg-runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(RL_ROOT / "cache/xdg-runtime", 0o700)
    # Two isolated six-rollout configurations fit below the 50 GiB project
    # budget even while the Phase155 six-task gate and RoboChallenge worker are
    # resident.  Run in pairs to halve the critical-path wall time without
    # sharing policy ports or X displays.
    for start in range(0, len(SPECS), 2):
        batch = SPECS[start:start + 2]
        with ThreadPoolExecutor(max_workers=len(batch)) as executor:
            futures = [
                executor.submit(evaluate_config, *spec, slot)
                for slot, spec in enumerate(batch)
            ]
            for future in futures:
                future.result()
    summarize()


if __name__ == "__main__":
    main()
