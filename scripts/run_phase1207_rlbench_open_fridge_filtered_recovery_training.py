#!/usr/bin/env python3
"""Train the matched OpenFridge recovery control on filtered train-only labels."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
FILTERED = ROOT / "results/phase1207_rlbench_open_fridge_temporal_recovery_filtered"
OUT = ROOT / "results/phase1207_rlbench_open_fridge_filtered_recovery_training"
FORMAL = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
INITIAL = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
OLD = ROOT / "results/phase879_rlbench_temporal_recovery_v3_data/open_fridge/manifest.json"


def main() -> None:
    manifests = [OLD, *sorted(FILTERED.glob("*/manifest.json"))]
    if len(manifests) != 10 or not all(path.is_file() for path in manifests):
        raise RuntimeError(f"expected ten manifests, got {manifests}")
    indices: list[int] = []
    samples = 0
    for path in manifests:
        artifact = json.loads(path.read_text())
        indices.extend(int(row["episode_index"]) for row in artifact["episodes"])
        samples += int(artifact["sample_count"])
    expected = sorted(set(range(64)) - {44})
    if sorted(indices) != expected:
        raise RuntimeError(f"unexpected episode coverage: {sorted(indices)}")
    if samples != 1326:
        raise RuntimeError(f"expected 1326 paired samples, got {samples}")
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    command = [
        str(PYTHON), str(ROOT / "scripts/train_rlbench_contact_recovery_v2.py"),
        "--correction-manifests", *(str(path) for path in manifests),
        "--formal-manifest", str(FORMAL),
        "--initial-adapter-checkpoint", str(INITIAL),
        "--output-dir", str(OUT),
        "--holdout-episodes", *(str(index) for index in range(56, 64)),
        "--rank", "16", "--recovery-horizon", "3",
        "--steps", "3000", "--batch-size", "128",
        "--learning-rate", "0.0003", "--negative-residual-weight", "5.0",
        "--eval-every", "100", "--workers", "4", "--seed", "20260911",
    ]
    print(f"[phase1207] verified episodes=63 samples={samples}", flush=True)
    print("[phase1207]", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
