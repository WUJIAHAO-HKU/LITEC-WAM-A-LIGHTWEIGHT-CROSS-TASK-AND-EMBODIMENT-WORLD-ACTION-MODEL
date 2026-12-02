#!/usr/bin/env python3
"""Re-run one known-success RLBench gate seed with a separate HD render camera."""

from __future__ import annotations

import argparse
import importlib
import shlex
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-module", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--display", required=True, type=int)
    parser.add_argument("--video-image-size", type=int, default=512)
    parser.add_argument(
        "--video-camera",
        choices=("front", "overhead", "over_shoulder_left", "over_shoulder_right"),
        default="front",
    )
    args = parser.parse_args()

    source = importlib.import_module(args.source_module)
    runner = source.runner
    runner.TASKS = (args.task,)
    runner.SEEDS = (args.seed,)
    original_evaluation_shell = runner.evaluation_shell

    def hd_evaluation_shell(task, seed, port, display, shard):
        return original_evaluation_shell(task, seed, port, display, shard) + (
            " --video-image-size " + shlex.quote(str(args.video_image_size))
            + " --video-camera " + shlex.quote(args.video_camera)
        )

    runner.evaluation_shell = hd_evaluation_shell
    sys.argv = [
        sys.argv[0],
        "--adapter", str(args.adapter),
        "--out", str(args.out),
        "--parallel", "1",
        "--port-base", str(args.port),
        "--display-base", str(args.display),
        "--compute-threads", "1",
    ]
    runner.main()


if __name__ == "__main__":
    main()
