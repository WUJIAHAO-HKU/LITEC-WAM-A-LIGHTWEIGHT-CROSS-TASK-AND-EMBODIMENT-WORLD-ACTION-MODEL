#!/usr/bin/env python3
"""Train the tiny eight-step, sequence-gripper OpenFridge regrasp expert."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
DATA = ROOT / "results/phase1209_rlbench_open_fridge_contact_regrasp_v4"
OUT = ROOT / "results/phase1210_rlbench_open_fridge_regrasp_training"
FORMAL = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
INITIAL = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"


def main() -> None:
    manifests = sorted(DATA.glob("*/manifest.json"))
    if len(manifests) != 10:
        raise RuntimeError(f"expected ten v4 manifests, got {manifests}")
    samples = 0
    regrasp = 0
    episodes: list[int] = []
    for path in manifests:
        artifact = json.loads(path.read_text())
        if artifact.get("schema") != "sparseroute-wam.rlbench-contact-regrasp.v4":
            raise RuntimeError(f"unexpected schema: {path}")
        samples += int(artifact["sample_count"])
        regrasp += int(artifact["contact_regrasp"]["regrasp_positive_samples"])
        episodes.extend(int(row["episode_index"]) for row in artifact["episodes"])
    if samples != 746 or regrasp != 184:
        raise RuntimeError(f"unexpected corpus counts: samples={samples} regrasp={regrasp}")
    if sorted(episodes) != sorted(set(range(64)) - {44}):
        raise RuntimeError("v4 corpus crossed or missed the documented train split")
    command = [
        str(PYTHON), str(ROOT / "scripts/train_rlbench_contact_recovery_v2.py"),
        "--correction-manifests", *(str(path) for path in manifests),
        "--formal-manifest", str(FORMAL),
        "--initial-adapter-checkpoint", str(INITIAL),
        "--output-dir", str(OUT),
        "--holdout-episodes", *(str(index) for index in range(56, 64)),
        "--rank", "16", "--recovery-horizon", "8", "--sequence-gripper",
        "--steps", "3000", "--batch-size", "128",
        "--learning-rate", "0.0003", "--negative-residual-weight", "5.0",
        "--eval-every", "100", "--workers", "4", "--seed", "20260911",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    print(f"[phase1210] verified samples={samples} regrasp={regrasp}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
