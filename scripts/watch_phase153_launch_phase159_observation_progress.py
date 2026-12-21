#!/usr/bin/env python3
"""Wait for Phase153/158 and fit four observation-grounded phase heads."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
DATA = ROOT / "data/rlbench_mt15_rgbd_pilot"
POINTS = ROOT / "data/rlbench_mt15_point_cache_g16"
MANIFEST = ROOT / "manifests/rlbench_eiwam_mt15_v1.json"
OUT = ROOT / "results/phase159_rlbench_observation_progress"
SOURCES = {
    "progress_h4_r256": ROOT / "results/phase153_rlbench_progress_point_route_full90/progress_h4_r256",
    "progress_h8_r256": ROOT / "results/phase153_rlbench_progress_point_route_full90/progress_h8_r256",
    "motion_h4_r256": ROOT / "results/phase158_rlbench_progress_motion_balanced_full90/motion_h4_r256",
    "motion_h8_r256": ROOT / "results/phase158_rlbench_progress_motion_balanced_full90/motion_h8_r256",
}


def main() -> None:
    def ready(path: Path) -> bool:
        summary = path / "summary.json"
        checkpoint = path / "route_best.pt"
        return (
            summary.is_file() and summary.stat().st_size > 0
            and checkpoint.is_file() and checkpoint.stat().st_size > 0
        )

    OUT.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    prior = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}" + (
        f":{prior}" if prior else ""
    )
    processes = []
    logs = []
    pending = dict(SOURCES)
    source_indices = {name: index for index, name in enumerate(SOURCES)}
    while pending:
        launched = False
        for name, source in list(pending.items()):
            if not ready(source):
                continue
            destination = OUT / name
            if (destination / "summary.json").exists() and (destination / "route_best.pt").exists():
                del pending[name]
                launched = True
                continue
            destination.mkdir(parents=True, exist_ok=True)
            log = (destination / "train.log").open("ab", buffering=0)
            logs.append(log)
            command = [
                str(PYTHON), "-u", str(ROOT / "scripts/train_phase159_rlbench_observation_progress.py"),
                "--manifest", str(MANIFEST),
                "--data-root", str(DATA),
                "--point-cache-root", str(POINTS),
                "--base-route-checkpoint", str(source / "route_best.pt"),
                "--output-dir", str(destination),
                "--train-episodes", "80", "--total-episodes", "90",
                "--rank", "128", "--point-width", "64", "--queries", "8",
                "--steps", "6000", "--batch-size", "256", "--workers", "6",
                "--eval-every", "200", "--learning-rate", "3e-4",
                "--seed", str(20265900 + source_indices[name]),
            ]
            process = subprocess.Popen(
                command, cwd=ROOT, env=environment, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            (destination / "train.pid").write_text(f"{process.pid}\n")
            processes.append((name, process))
            del pending[name]
            launched = True
        for name, process in processes:
            return_code = process.poll()
            if return_code not in {None, 0}:
                raise RuntimeError(f"observation-progress trainer failed early: {(name, return_code)}")
        if pending and not launched:
            time.sleep(15)
    failures = []
    for name, process in processes:
        return_code = process.wait()
        if return_code != 0:
            failures.append((name, return_code))
    for log in logs:
        log.close()
    if failures:
        raise RuntimeError(f"observation-progress trainers failed: {failures}")


if __name__ == "__main__":
    main()
