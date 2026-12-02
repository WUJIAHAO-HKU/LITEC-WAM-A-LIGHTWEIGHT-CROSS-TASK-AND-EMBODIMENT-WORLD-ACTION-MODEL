#!/usr/bin/env python3
"""Gate a train-only episodic trajectory route on fixed train-heldout seeds."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
P162 = ROOT / "results/phase162_rlbench_final_six_task_confirmation"
OUT = ROOT / "results/phase163_rlbench_episodic_trajectory_gate"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"
TASKS = ("open_microwave", "pick_and_lift", "plug_charger_in_power_supply")
SEEDS = (730080, 730081)
COLLECTORS = (1919, 1920, 1921, 1922, 1923)
CONFIGS = {
    "traj_l1_s025": {"lookahead": 1, "max_step": 0.025},
    "traj_l2_s025": {"lookahead": 2, "max_step": 0.025},
    "traj_l2_s040": {"lookahead": 2, "max_step": 0.040},
    "traj_l4_s040": {"lookahead": 4, "max_step": 0.040},
}


def ready(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def wait_for_phase162() -> None:
    while not ready(P162 / "summary.json"):
        time.sleep(30)


def set_collectors(signal: str) -> None:
    for pid in COLLECTORS:
        command = subprocess.run(
            ["ps", "-p", str(pid), "-o", "cmd="], capture_output=True, text=True
        ).stdout
        if "collect_phase125_rlbench_rgbd.py" in command:
            subprocess.run(["kill", f"-{signal}", str(pid)], check=True)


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


def policy_command(config: dict, port: int) -> list[str]:
    return [
        str(PYTHON), "-u", str(ROOT / "scripts/run_eiwam_rlbench.py"),
        "--adapter-checkpoint",
        str(ROOT / "results/phase82_rlbench_query_spatial_full10k/adapter_best.pt"),
        "--rlbench-root", str(RL_ROOT), "--host", "127.0.0.1", "--port", str(port),
        "--anchor-weight", "1.0", "--chunk-exec-steps", "4",
        "--position-only-tasks", "reach_target",
        "--trajectory-route-root", str(DATA),
        "--trajectory-route-tasks", *TASKS,
        "--trajectory-route-max-train-episode-index", "79",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", str(config["lookahead"]),
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", "16",
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", str(config["max_step"]),
        "--trajectory-route-max-rotation", "0.20",
    ]


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        count = 0
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(f"policy exited: {log.read_text(errors='replace')}")
            if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
                count += 1
        if count == len(processes):
            return
        time.sleep(1)
    raise TimeoutError("trajectory-route policies did not become ready")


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


def evaluate(name: str, config: dict, slot: int) -> None:
    destination = OUT / name
    policy_dir = destination / "policy_logs"
    policy_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}" + (
        f":{prior}" if prior else ""
    )
    base_port = 14200 + slot * len(TASKS)
    base_display = 870 + slot * len(TASKS)
    policies: list[subprocess.Popen] = []
    handles = []
    logs = []
    try:
        for index in range(len(TASKS)):
            log = policy_dir / f"port_{base_port + index}.log"
            handle = log.open("ab", buffering=0)
            handles.append(handle)
            process = subprocess.Popen(
                policy_command(config, base_port + index), cwd=ROOT, env=environment,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            )
            policies.append(process)
            logs.append(log)
        wait_ready(policies, logs)
        for seed in SEEDS:
            evaluations = []
            eval_handles = []
            for index, task in enumerate(TASKS):
                shard = destination / "trainheldout" / f"{task}_seed{seed}"
                result = shard / f"{task}.json"
                if valid_rollout(result):
                    continue
                (shard / "videos").mkdir(parents=True, exist_ok=True)
                handle = (shard / "evaluator.log").open("ab", buffering=0)
                eval_handles.append(handle)
                process = subprocess.Popen(
                    ["bash", "-lc", evaluation_shell(
                        task, seed, base_port + index, base_display + index, shard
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
                raise RuntimeError(f"trajectory-route eval failures: {failures}")
    finally:
        terminate(policies)
        for handle in handles:
            handle.close()


def config_result(name: str) -> dict:
    rows = []
    for path in sorted((OUT / name / "trainheldout").glob("*_seed*/*.json")):
        rows.extend(json.loads(path.read_text()).get("rollouts", []))
    per_task = {}
    for rollout in rows:
        row = per_task.setdefault(
            rollout["task"], {"successes": 0, "trials": 0, "errors": 0, "steps": 0}
        )
        row["successes"] += int(bool(rollout.get("success")))
        row["trials"] += 1
        row["errors"] += int(bool(rollout.get("error")))
        row["steps"] += int(rollout.get("steps", 0))
    for row in per_task.values():
        row["success_rate"] = row["successes"] / row["trials"]
    return {
        "settings": CONFIGS[name], "per_task": per_task,
        "successes": sum(row["successes"] for row in per_task.values()),
        "trials": sum(row["trials"] for row in per_task.values()),
        "errors": sum(row["errors"] for row in per_task.values()),
        "steps": sum(row["steps"] for row in per_task.values()),
    }


def summarize() -> None:
    configs = {name: config_result(name) for name in CONFIGS}
    for name, result in configs.items():
        if result["trials"] != len(TASKS) * len(SEEDS):
            raise RuntimeError(f"incomplete trajectory gate {name}: {result}")
    selected = min(
        configs,
        key=lambda name: (
            -configs[name]["successes"], configs[name]["errors"],
            configs[name]["steps"], name,
        ),
    )
    summary = {
        "schema": "sparseroute-wam.rlbench-phase163-episodic-trajectory-gate.v1",
        "selection_split": "trainheldout",
        "training_demo_seeds": [730000, 730079],
        "paired_rollout_seeds": list(SEEDS),
        "validation_used": False, "sealed_test_used": False,
        "route_inputs": ["task_id", "front_rgb", "wrist_rgb", "ee_pose", "gripper"],
        "simulator_privileged_state_used": False,
        "configs": configs, "selected": selected,
    }
    temporary = OUT / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, OUT / "summary.json")


def main() -> None:
    wait_for_phase162()
    OUT.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "cache/xdg-runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(RL_ROOT / "cache/xdg-runtime", 0o700)
    set_collectors("STOP")
    try:
        names = list(CONFIGS)
        for start in range(0, len(names), 2):
            pair = names[start : start + 2]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(pair)) as executor:
                futures = [
                    executor.submit(evaluate, name, CONFIGS[name], slot)
                    for slot, name in enumerate(pair)
                ]
                for future in futures:
                    future.result()
        summarize()
    finally:
        set_collectors("CONT")


if __name__ == "__main__":
    main()
