#!/usr/bin/env python3
"""Gate RGB-D-aligned train-only episodic routes for plug-charger."""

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
OUT = ROOT / "results/phase213_rlbench_train_seed72_contact_fidelity"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
TASK = "plug_charger_in_power_supply"
SEEDS = (730072,)
COLLECTORS = (1921, 1922)
CONFIGS = {
    "faithful_l1_s015_a2_r010": {
        "lookahead": 1, "max_step": 0.015, "search_ahead": 2,
        "max_rotation": 0.10,
    },
    "faithful_l1_s020_a4_r015": {
        "lookahead": 1, "max_step": 0.020, "search_ahead": 4,
        "max_rotation": 0.15,
    },
    "faithful_l2_s020_a4_r015": {
        "lookahead": 2, "max_step": 0.020, "search_ahead": 4,
        "max_rotation": 0.15,
    },
}


def set_collectors(signal: str) -> None:
    for pid in COLLECTORS:
        command = subprocess.run(
            ["ps", "-p", str(pid), "-o", "cmd="], capture_output=True, text=True
        ).stdout
        if "collect_phase125_rlbench_rgbd.py" in command:
            subprocess.run(["kill", f"-{signal}", str(pid)], check=True)


def terminate(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(10)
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
        "--trajectory-route-root", str(ROOT / "data/rlbench_mt15_rgbd_pilot"),
        "--trajectory-route-tasks", TASK,
        "--trajectory-route-max-train-episode-index", "79",
        "--trajectory-route-grid-size", "16",
        "--trajectory-route-lookahead", str(config["lookahead"]),
        "--trajectory-route-search-back", "2",
        "--trajectory-route-search-ahead", str(config["search_ahead"]),
        "--trajectory-route-orientation-weight", "0.04",
        "--trajectory-route-gripper-mismatch", "0.03",
        "--trajectory-route-max-step", str(config["max_step"]),
        "--trajectory-route-max-rotation", str(config["max_rotation"]),
    ]


def wait_ready(process: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(log.read_text(errors="replace"))
        if log.exists() and "serving official 8-D actions" in log.read_text(errors="replace"):
            return
        time.sleep(1)
    raise TimeoutError("aligned trajectory policy did not become ready")


def evaluation_shell(seed: int, port: int, display: int, shard: Path) -> str:
    q = shlex.quote
    command = [
        str(SIM_PYTHON), "controlvla_eval/run_rlbench_eval.py",
        "--tasks", TASK, "--variations", "0", "--episodes-per-variation", "1",
        "--seed-base", str(seed), "--max-steps", "400", "--image-size", "64",
        "--use-point-cloud", "--environment-step-timeout-seconds", "60", "--headless",
        "--host", "127.0.0.1", "--port", str(port),
        "--video-dir", str(shard / "videos"),
        "--results-json", str(shard / f"{TASK}.json"),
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
    port, display = 23300 + slot, 1600 + slot
    log = policy_dir / f"port_{port}.log"
    environment = dict(os.environ)
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}" + (
        f":{prior}" if prior else ""
    )
    with log.open("ab", buffering=0) as handle:
        policy = subprocess.Popen(
            policy_command(config, port), cwd=ROOT, env=environment,
            stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            wait_ready(policy, log)
            for seed in SEEDS:
                shard = destination / "train" / f"{TASK}_seed{seed}"
                (shard / "videos").mkdir(parents=True, exist_ok=True)
                with (shard / "evaluator.log").open("ab", buffering=0) as eval_log:
                    evaluation = subprocess.run(
                        ["bash", "-lc", evaluation_shell(seed, port, display, shard)],
                        cwd=RL_ROOT, stdout=eval_log, stderr=subprocess.STDOUT,
                    )
                if evaluation.returncode != 0:
                    raise RuntimeError(f"aligned route eval failed {name} seed={seed}")
        finally:
            terminate(policy)


def summarize() -> None:
    configs = {}
    for name, settings in CONFIGS.items():
        rows = []
        for path in sorted((OUT / name / "train").glob("*/*.json")):
            rows.extend(json.loads(path.read_text()).get("rollouts", []))
        if len(rows) != len(SEEDS):
            raise RuntimeError(f"incomplete aligned route config: {name}")
        configs[name] = {
            "settings": settings,
            "successes": sum(int(bool(row.get("success"))) for row in rows),
            "trials": len(rows),
            "errors": sum(int(bool(row.get("error"))) for row in rows),
            "steps": sum(int(row.get("steps", 0)) for row in rows),
        }
    selected = min(
        configs,
        key=lambda name: (
            -configs[name]["successes"], configs[name]["errors"],
            configs[name]["steps"], name,
        ),
    )
    summary = {
        "schema": "sparseroute-wam.rlbench-phase213-contact-fidelity.v1",
        "selection_split": "train",
        "training_demo_seeds": [730000, 730079],
        "paired_rollout_seeds": list(SEEDS),
        "validation_used": False, "sealed_test_used": False,
        "alignment": "train-seed contact-fidelity route replay sweep",
        "simulator_privileged_state_used": False,
        "configs": configs, "selected": selected,
    }
    temporary = OUT / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary, OUT / "summary.json")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (RL_ROOT / "cache/xdg-runtime").mkdir(parents=True, exist_ok=True)
    os.chmod(RL_ROOT / "cache/xdg-runtime", 0o700)
    set_collectors("STOP")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(CONFIGS)) as executor:
            futures = [
                executor.submit(evaluate, name, config, slot)
                for slot, (name, config) in enumerate(CONFIGS.items())
            ]
            for future in futures:
                future.result()
        summarize()
    finally:
        set_collectors("CONT")


if __name__ == "__main__":
    main()
