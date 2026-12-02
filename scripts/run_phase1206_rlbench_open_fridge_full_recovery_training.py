#!/usr/bin/env python3
"""Build temporal labels and train the full train-only OpenFridge recovery head."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
SIM_PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
PYTHON = Path("/root/miniconda3/envs/libero/bin/python")
V2_ROOT = ROOT / "results/phase1205_rlbench_open_fridge_contact_recovery_data"
V3_ROOT = ROOT / "results/phase1206_rlbench_open_fridge_temporal_recovery_data"
TRAIN_OUT = ROOT / "results/phase1206_rlbench_open_fridge_full_recovery_training"
TRAJECTORIES = ROOT / "data/rlbench_mt15_rgbd_pilot"
FORMAL = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
INITIAL = (
    ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    print("[phase1206]", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main() -> None:
    sources = [V2_ROOT / "shard16/manifest.json"]
    sources.extend(sorted(V2_ROOT.glob("shard_*/manifest.json")))
    if len(sources) != 9 or not all(path.is_file() for path in sources):
        raise RuntimeError(f"expected nine completed new-data manifests, got {sources}")
    temporal_manifests = [
        ROOT / "results/phase879_rlbench_temporal_recovery_v3_data/open_fridge/manifest.json"
    ]
    for source in sources:
        destination = V3_ROOT / source.parent.name
        run([
            str(SIM_PYTHON),
            str(ROOT / "scripts/build_rlbench_temporal_recovery_v3.py"),
            "--source-manifest", str(source),
            "--trajectory-root", str(TRAJECTORIES),
            "--rlbench-root", str(RL_ROOT),
            "--output-dir", str(destination),
            "--horizon", "3",
        ])
        temporal_manifests.append(destination / "manifest.json")
    indices = []
    samples = 0
    for path in temporal_manifests:
        artifact = json.loads(path.read_text())
        indices.extend(int(row["episode_index"]) for row in artifact["episodes"])
        samples += int(artifact["sample_count"])
    expected = sorted(set(range(64)) - {44})
    if sorted(indices) != expected:
        raise RuntimeError(
            "temporal corpus must contain every train episode except the "
            f"twice-unreachable episode 44: {indices}"
        )
    retry = json.loads((V2_ROOT / "retry44/manifest.json").read_text())
    skipped = retry.get("skipped_episodes", [])
    if (
        len(skipped) != 1
        or int(skipped[0].get("episode_index", -1)) != 44
        or skipped[0].get("reason") != "no_valid_correction_samples"
    ):
        raise RuntimeError("episode-44 exclusion lacks reproducible failure evidence")
    print(
        f"[phase1206] verified episodes=63 samples={samples} "
        "excluded_episode=44 reason=twice_unreachable",
        flush=True,
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    run([
        str(PYTHON), str(ROOT / "scripts/train_rlbench_contact_recovery_v2.py"),
        "--correction-manifests", *(str(path) for path in temporal_manifests),
        "--formal-manifest", str(FORMAL),
        "--initial-adapter-checkpoint", str(INITIAL),
        "--output-dir", str(TRAIN_OUT),
        "--holdout-episodes", *(str(index) for index in range(56, 64)),
        "--rank", "16",
        "--recovery-horizon", "3",
        "--steps", "3000",
        "--batch-size", "128",
        "--learning-rate", "0.0003",
        "--negative-residual-weight", "5.0",
        "--eval-every", "100",
        "--workers", "4",
        "--seed", "20260911",
    ], env=env)


if __name__ == "__main__":
    main()
