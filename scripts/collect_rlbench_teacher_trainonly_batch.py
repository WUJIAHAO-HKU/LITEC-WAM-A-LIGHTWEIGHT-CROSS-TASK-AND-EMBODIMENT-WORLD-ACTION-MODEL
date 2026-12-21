#!/usr/bin/env python3
"""Collect independent optimization-seed teacher traces with separate simulator ports."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("pick_and_lift", "slide_cabinet_open"), required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--seed-end", type=int, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--port-base", type=int, required=True)
    parser.add_argument("--display-base", type=int, required=True)
    args = parser.parse_args()
    if not 730000 <= args.seed_start <= args.seed_end <= 730063:
        raise ValueError("batch may use optimization seeds 730000..730063 only")
    for seed in range(args.seed_start, args.seed_end + 1):
        offset = seed - args.seed_start
        output = args.out_root / f"phase1698_teacher_trainonly_{args.task}_{seed}"
        source = output / "source.json"
        if source.is_file():
            report = json.loads(source.read_text())
            if report.get("seed") != seed or report.get("task") != args.task:
                raise ValueError(f"existing source does not match {seed}")
            print(json.dumps({"seed": seed, "status": "already_complete",
                              "success": report["teacher_success"]}), flush=True)
            continue
        command = [
            sys.executable, str(Path(__file__).with_name(
                "collect_rlbench_teacher_trainonly_trace.py")),
            "--task", args.task, "--seed", str(seed), "--out", str(output),
            "--port", str(args.port_base + offset * 2),
            "--display", str(args.display_base + offset * 2),
        ]
        print(json.dumps({"seed": seed, "status": "started"}), flush=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
