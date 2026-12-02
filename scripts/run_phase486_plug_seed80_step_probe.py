#!/usr/bin/env python3
"""Probe slower closed-loop approach steps for marginal PlugCharger seed 730080."""

from __future__ import annotations

import argparse

import run_phase354_plug_sparse_rank1_gate_full10 as trial


parser = argparse.ArgumentParser()
parser.add_argument("--tag", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--display", type=int, required=True)
parser.add_argument("--max-step", type=float, required=True)
parser.add_argument("--wiggle", type=float, default=0.0)
args = parser.parse_args()

trial.base.OUT = (
    trial.base.ROOT / f"results/phase486_rlbench_plug_seed80_step_{args.tag}"
)
trial.base.SEEDS = (730080,)
trial.base.PARALLEL = 1
trial.base.PORT_BASE = args.port
trial.base.DISPLAY_BASE = args.display
parent_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return parent_policy_command(task, port) + [
        "--trajectory-route-max-step", str(args.max_step),
        "--trajectory-route-plug-terminal-extension", "0.002",
        "--trajectory-route-plug-insertion-dwell-steps", "12",
        "--trajectory-route-plug-contact-margin-route-indices", "47",
        "--trajectory-route-plug-insertion-wiggle", str(args.wiggle),
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
