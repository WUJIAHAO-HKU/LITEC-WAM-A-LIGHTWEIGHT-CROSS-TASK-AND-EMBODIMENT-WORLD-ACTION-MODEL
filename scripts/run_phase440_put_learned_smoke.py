#!/usr/bin/env python3
"""Train-heldout closed-loop smoke test for PutUmbrella learned adapters."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
OUT = ROOT / "results/phase440_rlbench_put_learned_smoke"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
TASK = "put_umbrella_in_umbrella_stand"
SEED = 730080
CANDIDATES = (
    ("initial_chunk4", ROOT / "results/phase220_rlbench_strict80_adapter/r32_t128_phase/adapter_best.pt", 1.0, 4),
    ("lr1e4_chunk4", ROOT / "results/phase439_rlbench_put_task_action/lr1e4/adapter_best.pt", 1.0, 4),
    ("lr3e4_chunk4", ROOT / "results/phase439_rlbench_put_task_action/lr3e4/adapter_best.pt", 1.0, 4),
    ("lr1e4_chunk1", ROOT / "results/phase439_rlbench_put_task_action/lr1e4/adapter_best.pt", 1.0, 1),
)


def terminate(processes: list[subprocess.Popen]) -> None:
    for process in processes:
        if process.poll() is None:
            process.terminate()
    deadline = time.monotonic() + 10
    for process in processes:
        if process.poll() is None:
            try:
                process.wait(max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()


def wait_ready(processes: list[subprocess.Popen], logs: list[Path]) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        for process, log in zip(processes, logs):
            if process.poll() is not None:
                raise RuntimeError(log.read_text(errors="replace"))
        if all(log.exists() and "serving official 8-D actions" in log.read_text(errors="replace") for log in logs):
            return
        time.sleep(1)
    raise TimeoutError("policy servers did not become ready")


def eval_shell(port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", TASK, "--variations", "0", "--episodes-per-variation", "1",
        "--seed-base", str(SEED), "--max-steps", "400", "--image-size", "64",
        "--use-point-cloud", "--environment-step-timeout-seconds", "60", "--headless",
        "--host", "127.0.0.1", "--port", str(port),
        "--video-dir", str(shard / "videos"),
        "--results-json", str(shard / "result.json"),
    ]
    return " && ".join((
        f"cd {q(str(RL_ROOT))}", "source env/activate_rlbench.sh",
        f"bash env/start_xorg_headless.sh {display}", f"export DISPLAY=:{display}",
        f"export XDG_RUNTIME_DIR={q(str(RL_ROOT / 'cache/xdg-runtime'))}",
        " ".join(q(part) for part in command),
    ))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    policies: list[subprocess.Popen] = []
    evals: list[subprocess.Popen] = []
    handles = []
    logs: list[Path] = []
    try:
        for slot, (name, adapter, anchor, chunk) in enumerate(CANDIDATES):
            shard = OUT / name
            shard.mkdir(parents=True, exist_ok=True)
            log = shard / "policy.log"
            handle = log.open("wb", buffering=0)
            handles.append(handle); logs.append(log)
            command = [
                str(PYTHON), "-u", str(ROOT / "scripts/run_eiwam_rlbench.py"),
                "--adapter-checkpoint", str(adapter), "--rlbench-root", str(RL_ROOT),
                "--host", "127.0.0.1", "--port", str(19100 + slot),
                "--anchor-weight", str(anchor), "--chunk-exec-steps", str(chunk),
            ]
            policies.append(subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                               stderr=subprocess.STDOUT, start_new_session=True))
        wait_ready(policies, logs)
        for slot, (name, _, _, _) in enumerate(CANDIDATES):
            shard = OUT / name
            (shard / "videos").mkdir(exist_ok=True)
            handle = (shard / "evaluator.log").open("wb", buffering=0)
            handles.append(handle)
            evals.append(subprocess.Popen(
                ["bash", "-lc", eval_shell(19100 + slot, 1410 + slot, shard)],
                cwd=RL_ROOT, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            ))
        codes = [process.wait() for process in evals]
        if any(codes):
            raise RuntimeError(f"evaluator exit codes: {codes}")
    finally:
        terminate(policies + evals)
        for handle in handles:
            handle.close()
    rows = {}
    for name, adapter, anchor, chunk in CANDIDATES:
        result = json.loads((OUT / name / "result.json").read_text())["rollouts"][0]
        rows[name] = {
            "success": bool(result["success"]), "error": result.get("error"),
            "steps": result.get("steps"), "adapter": str(adapter),
            "anchor_weight": anchor, "chunk_exec_steps": chunk,
        }
    summary = {
        "schema": "sparseroute-wam.rlbench-phase440-put-learned-smoke.v1",
        "selection_split": "trainheldout", "rollout_seed": SEED,
        "validation_used": False, "sealed_test_used": False, "candidates": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
