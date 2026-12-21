#!/usr/bin/env python3
"""Closed-loop MT15 gate using only the learned EI-WAM policy.

Protocol contract:
  * optimization episodes: 0--63
  * offline model-selection episodes: 64--71
  * this closed-loop gate: 72--79
  * official validation episodes 80--89 and sealed test are never accessed

No trajectory replay, task-specific correction, or hand-authored servo is enabled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
TASKS = (
    "reach_target", "close_box", "close_microwave",
    "plug_charger_in_power_supply", "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand", "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open", "close_fridge", "pick_and_lift", "open_box",
    "open_microwave", "unplug_charger", "toilet_seat_up", "open_fridge",
)
SEEDS = tuple(range(730072, 730080))
SUMMARY_SCHEMA = "sparseroute-wam.rlbench-phase509-trainonly-pure-wam-gate.v1"
POLICY_METADATA_EXTRA: dict = {}
EVALUATION_IMAGE_SIZE = 64


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def result_path(out: Path, task: str, seed: int) -> Path:
    return out / "closed_loop_gate" / f"{task}_seed{seed}" / f"{task}.json"


def valid(path: Path) -> bool:
    try:
        rows = json.loads(path.read_text()).get("rollouts", [])
        # A simulator/runtime error recorded for a completed attempted rollout
        # is a legitimate failure, not permission to resample the same seed.
        # Only missing or structurally incomplete results are rerun.
        return len(rows) == 1 and "success" in rows[0]
    except (OSError, json.JSONDecodeError):
        return False


def policy_command(adapter: Path, port: int) -> list[str]:
    return [
        str(PYTHON), "-u", str(ROOT / "scripts/run_eiwam_rlbench.py"),
        "--adapter-checkpoint", str(adapter),
        "--rlbench-root", str(RL_ROOT), "--host", "127.0.0.1", "--port", str(port),
        "--anchor-weight", "1.0", "--chunk-exec-steps", "4",
    ]


def evaluation_shell(task: str, seed: int, port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    variation = "1" if task == "slide_cabinet_open" else "0"
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", task, "--variations", variation,
        "--episodes-per-variation", "1", "--seed-base", str(seed),
        "--max-steps", "400", "--image-size", str(EVALUATION_IMAGE_SIZE), "--use-point-cloud",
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
    raise TimeoutError("Phase509 policy servers did not become ready")


def evaluate_batch(
    jobs: list[tuple[str, int]], batch_index: int, adapter: Path, out: Path,
    port_base: int, display_base: int,
) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    policies: list[subprocess.Popen] = []
    policy_handles = []
    policy_logs: list[Path] = []
    evaluations: list[tuple[str, int, subprocess.Popen]] = []
    eval_handles = []
    try:
        active = [(task, seed) for task, seed in jobs if not valid(result_path(out, task, seed))]
        for slot, (task, seed) in enumerate(active):
            log = out / "policy_logs" / f"batch{batch_index}_{task}_seed{seed}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = log.open("wb", buffering=0)
            policy_handles.append(handle)
            policy_logs.append(log)
            policies.append(subprocess.Popen(
                policy_command(adapter, port_base + slot), cwd=ROOT, env=environment,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
        if not active:
            return
        wait_ready(policies, policy_logs)
        for slot, (task, seed) in enumerate(active):
            shard = result_path(out, task, seed).parent
            (shard / "videos").mkdir(parents=True, exist_ok=True)
            handle = (shard / "evaluator.log").open("wb", buffering=0)
            eval_handles.append(handle)
            evaluations.append((task, seed, subprocess.Popen(
                ["bash", "-lc", evaluation_shell(
                    task, seed, port_base + slot, display_base + slot, shard
                )],
                cwd=RL_ROOT, env=environment,
                stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )))
        # Reclaim each policy server as soon as its paired rollout completes.
        # A single slow 400-step rollout must not keep every already-idle GPU
        # replica in the batch resident until the final evaluator exits.
        pending = set(range(len(evaluations)))
        failures = []
        while pending:
            for index in tuple(pending):
                task, seed, process = evaluations[index]
                returncode = process.poll()
                if returncode is None:
                    continue
                pending.remove(index)
                if policies[index].poll() is None:
                    policies[index].terminate()
                if returncode != 0:
                    failures.append((task, seed, returncode))
            if pending:
                time.sleep(0.25)
        if failures:
            raise RuntimeError(f"Phase509 evaluations failed: {failures}")
    finally:
        terminate(policies)
        for handle in policy_handles + eval_handles:
            handle.close()


def summarize(adapter: Path, out: Path) -> dict:
    per_task = {}
    for task in TASKS:
        rows = []
        for seed in SEEDS:
            rows.extend(json.loads(result_path(out, task, seed).read_text())["rollouts"])
        successes = sum(bool(row["success"]) for row in rows)
        error_types = {}
        for row in rows:
            if row.get("error") is not None:
                name = str(row["error"])
                error_types[name] = error_types.get(name, 0) + 1
        per_task[task] = {
            "successes": successes, "trials": len(rows),
            "success_rate": successes / len(rows),
            "errors": sum(error_types.values()), "error_types": error_types,
        }
    successes = sum(row["successes"] for row in per_task.values())
    trials = sum(row["trials"] for row in per_task.values())
    summary = {
        "schema": SUMMARY_SCHEMA,
        "protocol": {
            "optimization_episode_indices": [0, 63],
            "offline_selection_episode_indices": [64, 71],
            "closed_loop_gate_episode_indices": [72, 79],
            "official_validation_episode_indices": [80, 89],
            "official_validation_used": False,
            "sealed_test_used": False,
        },
        "policy": {
            "adapter": str(adapter), "adapter_sha256": sha256(adapter),
            "anchor_weight": 1.0, "chunk_exec_steps": 4,
            "trajectory_route_enabled": False,
            "task_specific_corrections_enabled": False,
            "hand_authored_servo_enabled": False,
            "compute_threads": int(os.environ.get("OMP_NUM_THREADS", "1")),
            **POLICY_METADATA_EXTRA,
        },
        "rollout_seeds": list(SEEDS), "successes": successes, "trials": trials,
        "errors": sum(row["errors"] for row in per_task.values()),
        "macro_success_rate": sum(row["success_rate"] for row in per_task.values()) / len(per_task),
        "micro_success_rate": successes / trials, "per_task": per_task,
    }
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, out / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path,
        default=ROOT / "results/phase509_rlbench_trainonly_pure_wam_gate",
    )
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--port-base", type=int, default=26000)
    parser.add_argument("--display-base", type=int, default=5100)
    parser.add_argument("--compute-threads", type=int, default=1)
    args = parser.parse_args()
    if args.compute_threads < 1:
        raise ValueError("compute threads must be positive")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.compute_threads)
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    args.adapter = args.adapter.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "cache/xdg-runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(RL_ROOT / "cache/xdg-runtime", 0o700)
    jobs = [(task, seed) for task in TASKS for seed in SEEDS]
    for start in range(0, len(jobs), args.parallel):
        batch_index = start // args.parallel
        # A just-closed policy connection can keep the previous listening
        # address unavailable briefly.  Give every batch its own port slice so
        # fast resource reclamation cannot race the kernel's socket teardown.
        batch_port_base = args.port_base + batch_index * args.parallel
        evaluate_batch(
            jobs[start : start + args.parallel], batch_index,
            args.adapter, args.out, batch_port_base, args.display_base,
        )
    incomplete = [(task, seed) for task, seed in jobs if not valid(result_path(args.out, task, seed))]
    if incomplete:
        raise RuntimeError(f"incomplete or infrastructure-error trials: {incomplete}")
    summarize(args.adapter, args.out)


if __name__ == "__main__":
    main()
