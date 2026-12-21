#!/usr/bin/env python3
"""Collect OpenFridge train-only recovery data over episodes 17--63 in parallel."""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
PYTHON = RL_ROOT / "env/conda-prefix/bin/python"
COLLECTOR = ROOT / "scripts/collect_rlbench_contact_recovery_v2.py"
MANIFEST = ROOT / "manifests/rlbench_eiwam_mt15_trainonly64_8_gate8_v1.json"
OUT = ROOT / "results/phase1205_rlbench_open_fridge_contact_recovery_data"
SHARDS = (
    (17, 23), (23, 29), (29, 35), (35, 41),
    (41, 47), (47, 53), (53, 59), (59, 64),
)


def command(start: int, stop: int, display: int, output: Path) -> str:
    q = shlex.quote
    indices = [str(i) for i in range(start, stop)]
    args = [
        str(PYTHON), str(COLLECTOR),
        "--rlbench-root", str(RL_ROOT),
        "--manifest", str(MANIFEST),
        "--task", "open_fridge",
        "--episode-indices", *indices,
        "--output-dir", str(output),
        "--samples-per-episode", "12",
        "--lookahead", "8",
        "--perturbation-min-m", "0.006",
        "--perturbation-max-m", "0.030",
        "--seed", str(912000 + start),
    ]
    setup = [
        f"cd {q(str(ROOT))}",
        f"source {q(str(RL_ROOT / 'env/activate_rlbench.sh'))}",
        f"bash {q(str(RL_ROOT / 'env/start_xorg_headless.sh'))} {display}",
        f"export DISPLAY=:{display}",
        f"export XDG_RUNTIME_DIR={q(str(RL_ROOT / 'cache/xdg-runtime'))}",
        (
            "export PYTHONPATH="
            f"{q(str(ROOT / 'src'))}:{q(str(ROOT / 'scripts'))}:"
            f"{q(str(RL_ROOT / 'rlbench_upstream'))}:"
            f"{q(str(RL_ROOT / 'controlvla_eval'))}"
        ),
        " ".join(q(value) for value in args),
    ]
    return " && ".join(setup)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for slot, (start, stop) in enumerate(SHARDS):
        shard = OUT / f"shard_{start:02d}_{stop - 1:02d}"
        log = shard / "collector.log"
        shard.mkdir(parents=True, exist_ok=True)
        handle = log.open("wb", buffering=0)
        process = subprocess.Popen(
            ["bash", "-lc", command(start, stop, 131 + slot, shard)],
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        jobs.append((start, stop, process, handle, log))
        print(f"[phase1205] launched episodes={start}..{stop - 1} pid={process.pid}", flush=True)
    while True:
        active = 0
        state = []
        for start, stop, process, _, _ in jobs:
            code = process.poll()
            if code is None:
                active += 1
                state.append(f"{start}-{stop - 1}:running")
            else:
                state.append(f"{start}-{stop - 1}:exit{code}")
        print("[phase1205] " + " ".join(state), flush=True)
        if active == 0:
            break
        time.sleep(15)
    failed = []
    for start, stop, process, handle, log in jobs:
        handle.close()
        if process.returncode != 0:
            failed.append((start, stop, process.returncode, log))
    if failed:
        raise RuntimeError(f"collector shards failed: {failed}")
    print("[phase1205] all shards completed", flush=True)


if __name__ == "__main__":
    main()
