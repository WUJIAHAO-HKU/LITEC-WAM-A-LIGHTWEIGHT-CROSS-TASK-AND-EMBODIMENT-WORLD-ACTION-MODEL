#!/usr/bin/env python3
"""Low-concurrency seed-80 probe for route-47 plug release precision."""

from __future__ import annotations

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--threshold", type=float, required=True)
parser.add_argument("--tag", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--display", type=int, required=True)
parser.add_argument("--dwell", type=int, default=12)
args = parser.parse_args()

import run_phase354_plug_sparse_rank1_gate_full10 as trial


trial.base.OUT = (
    trial.base.ROOT
    / f"results/phase424_rlbench_plug_seed80_threshold_{args.tag}"
)
trial.base.SEEDS = (730080,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = args.port
trial.base.DISPLAY_BASE = args.display
base_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-plug-terminal-extension",
        "0.002",
        "--trajectory-route-plug-insertion-dwell-steps",
        str(args.dwell),
        "--trajectory-route-plug-contact-margin-route-indices",
        "47",
        "--trajectory-route-plug-insertion-position-threshold",
        str(args.threshold),
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
