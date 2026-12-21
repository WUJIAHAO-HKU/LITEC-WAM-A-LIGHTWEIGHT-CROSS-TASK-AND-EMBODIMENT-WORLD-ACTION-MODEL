#!/usr/bin/env python3
"""Confirm the selected six-task route under the finalized robust runtime.

The complete 18-rollout train-heldout panel is rerun, rather than selectively
retrying failed shards.  This keeps the comparison honest after numerical
robustness fixes and does not access validation or sealed-test seeds.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
P153 = ROOT / "results/phase153_rlbench_progress_point_route_full90"
P158 = ROOT / "results/phase158_rlbench_progress_motion_balanced_full90"
P159 = ROOT / "results/phase159_rlbench_observation_progress"
P161 = ROOT / "results/phase161_rlbench_observation_progress_six_task_gate"
OUT = ROOT / "results/phase162_rlbench_final_six_task_confirmation"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
TASKS = (
    "open_box", "open_microwave", "open_fridge", "pick_and_lift",
    "plug_charger_in_power_supply", "toilet_seat_up",
)
SEEDS = (730080, 730081, 730082)
PORT_BASE = 14100
DISPLAY_BASE = 860
PROGRESS_MAX_ADVANCE = 0.02

# checkpoint, horizon, limit scale, observation progress
SPECS = {
    "progress_h4_cont_l025": (P153 / "progress_h4_r256/route_best.pt", 4, 0.25, False),
    "progress_h4_cont_l100": (P153 / "progress_h4_r256/route_best.pt", 4, 1.00, False),
    "progress_h8_cont_l025": (P153 / "progress_h8_r256/route_best.pt", 8, 0.25, False),
    "progress_h8_cont_l100": (P153 / "progress_h8_r256/route_best.pt", 8, 1.00, False),
    "motion_h4_cont_l025": (P158 / "motion_h4_r256/route_best.pt", 4, 0.25, False),
    "motion_h4_cont_l100": (P158 / "motion_h4_r256/route_best.pt", 4, 1.00, False),
    "motion_h8_cont_l025": (P158 / "motion_h8_r256/route_best.pt", 8, 0.25, False),
    "motion_h8_cont_l100": (P158 / "motion_h8_r256/route_best.pt", 8, 1.00, False),
    "obs_progress_h4_l025": (P159 / "progress_h4_r256/route_best.pt", 4, 0.25, True),
    "obs_progress_h4_l100": (P159 / "progress_h4_r256/route_best.pt", 4, 1.00, True),
    "obs_progress_h8_l025": (P159 / "progress_h8_r256/route_best.pt", 8, 0.25, True),
    "obs_progress_h8_l100": (P159 / "progress_h8_r256/route_best.pt", 8, 1.00, True),
    "obs_motion_h4_l025": (P159 / "motion_h4_r256/route_best.pt", 4, 0.25, True),
    "obs_motion_h4_l100": (P159 / "motion_h4_r256/route_best.pt", 4, 1.00, True),
    "obs_motion_h8_l025": (P159 / "motion_h8_r256/route_best.pt", 8, 0.25, True),
    "obs_motion_h8_l100": (P159 / "motion_h8_r256/route_best.pt", 8, 1.00, True),
}


def ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def wait_for_selection() -> dict:
    while not ready(P161 / "summary.json"):
        time.sleep(30)
    return json.loads((P161 / "summary.json").read_text())


def resolve_name(summary: dict) -> str:
    selected = str(summary["selected"])
    if selected == "phase155_selected":
        selected = str(summary["phase155_selected_name"])
    if selected not in SPECS:
        raise ValueError(f"unsupported Phase161 selection: {selected}")
    return selected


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


def policy_command(
    checkpoint: Path, horizon: int, limit_scale: float, port: int
) -> list[str]:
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


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        count = 0
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(f"policy server exited early: {log.read_text(errors='replace')}")
            if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
                count += 1
        if count == len(processes):
            return
        time.sleep(1)
    raise TimeoutError("Phase162 policy servers did not become ready")


def valid_rollout(path: Path) -> bool:
    if not ready(path):
        return False
    try:
        return len(json.loads(path.read_text()).get("rollouts", [])) == 1
    except (OSError, json.JSONDecodeError):
        return False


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
        f"cd {q(str(RL_ROOT))}", "source env/activate_rlbench.sh",
        f"bash env/start_xorg_headless.sh {display}", f"export DISPLAY=:{display}",
        f"export XDG_RUNTIME_DIR={q(str(RL_ROOT / 'cache/xdg-runtime'))}",
        " ".join(q(part) for part in command),
    ))


def evaluate(name: str, checkpoint: Path, horizon: int, limit_scale: float) -> None:
    destination = OUT / name
    policy_dir = destination / "policy_logs"
    policy_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}" + (f":{prior}" if prior else "")
    policies: list[subprocess.Popen] = []
    handles = []
    logs = []
    try:
        for index in range(6):
            log_path = policy_dir / f"port_{PORT_BASE + index}.log"
            handle = log_path.open("ab", buffering=0)
            handles.append(handle)
            process = subprocess.Popen(
                policy_command(checkpoint, horizon, limit_scale, PORT_BASE + index),
                cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            policies.append(process)
            logs.append(log_path)
            (policy_dir / f"port_{PORT_BASE + index}.pid").write_text(f"{process.pid}\n")
        wait_ready(policies, logs)
        for seed in SEEDS:
            evaluations = []
            eval_handles = []
            for task_index, task in enumerate(TASKS):
                shard = destination / "trainheldout" / f"{task}_seed{seed}"
                result = shard / f"{task}.json"
                if valid_rollout(result):
                    continue
                (shard / "videos").mkdir(parents=True, exist_ok=True)
                handle = (shard / "evaluator.log").open("ab", buffering=0)
                eval_handles.append(handle)
                process = subprocess.Popen(
                    ["bash", "-lc", evaluation_shell(
                        task, seed, PORT_BASE + task_index,
                        DISPLAY_BASE + task_index, shard,
                    )], cwd=RL_ROOT, stdout=handle, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                evaluations.append((task, process))
            failures = []
            for task, process in evaluations:
                code = process.wait()
                if code != 0:
                    failures.append((task, seed, code))
            for handle in eval_handles:
                handle.close()
            if failures:
                raise RuntimeError(f"RLBench evaluations failed: {failures}")
    finally:
        terminate(policies)
        for handle in handles:
            handle.close()


def summarize(name: str, observation_progress: bool) -> None:
    rows = []
    for path in sorted((OUT / name / "trainheldout").glob("*_seed*/*.json")):
        rows.extend(json.loads(path.read_text()).get("rollouts", []))
    per_task: dict[str, dict] = {}
    for rollout in rows:
        row = per_task.setdefault(rollout["task"], {
            "successes": 0, "trials": 0, "errors": 0, "recoveries": 0, "steps": 0,
        })
        row["successes"] += int(bool(rollout.get("success")))
        row["trials"] += 1
        row["errors"] += int(bool(rollout.get("error")))
        row["recoveries"] += int(rollout.get("recovery_count", 0))
        row["steps"] += int(rollout.get("steps", 0))
    for row in per_task.values():
        row["success_rate"] = row["successes"] / row["trials"]
    result = {
        "schema": "sparseroute-wam.rlbench-phase162-final-six-task-confirmation.v1",
        "selection_split": "trainheldout", "train_seed_range": [730000, 730099],
        "training_demo_seeds": [730000, 730079], "rollout_seeds": list(SEEDS),
        "validation_used": False, "sealed_test_used": False,
        "selection_frozen_before_confirmation": True,
        "runtime_guards": ["finite_point_rays", "single_invalid_pose_latch", "single_invalid_latent_hold"],
        "selected_config": name, "observation_grounded_progress": observation_progress,
        "per_task": per_task,
        "successes": sum(row["successes"] for row in per_task.values()),
        "trials": sum(row["trials"] for row in per_task.values()),
        "errors": sum(row["errors"] for row in per_task.values()),
        "recoveries": sum(row["recoveries"] for row in per_task.values()),
        "steps": sum(row["steps"] for row in per_task.values()),
    }
    if result["trials"] != 18:
        raise RuntimeError(f"incomplete Phase162 confirmation: {result}")
    temporary = OUT / "summary.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    os.replace(temporary, OUT / "summary.json")


def main() -> None:
    phase161 = wait_for_selection()
    name = resolve_name(phase161)
    checkpoint, horizon, limit_scale, observation_progress = SPECS[name]
    if not ready(checkpoint):
        raise FileNotFoundError(checkpoint)
    OUT.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "cache/xdg-runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(RL_ROOT / "cache/xdg-runtime", 0o700)
    evaluate(name, checkpoint, horizon, limit_scale)
    summarize(name, observation_progress)


if __name__ == "__main__":
    main()
