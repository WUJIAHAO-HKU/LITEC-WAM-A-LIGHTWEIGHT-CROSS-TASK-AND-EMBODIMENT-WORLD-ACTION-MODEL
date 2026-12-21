#!/usr/bin/env python3
"""Smoke test smaller Cartesian steps for the SlideCabinet seed88 pull."""

from __future__ import annotations

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--tag", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--display", type=int, required=True)
parser.add_argument("--step", type=float, default=0.01)
parser.add_argument("--locked", action="store_true")
args = parser.parse_args()

import run_phase377_slide_sparse_rank2_chain_full10 as champion


champion.trial.base.OUT = (
    champion.trial.base.ROOT / f"results/phase432_rlbench_slide_seed88_{args.tag}"
)
champion.trial.base.SEEDS = (730088,)
champion.trial.base.PARALLEL = 1
champion.trial.base.PORT_BASE = args.port
champion.trial.base.DISPLAY_BASE = args.display
base_policy_command = champion.trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = base_policy_command(task, port) + [
        "--trajectory-route-max-step",
        str(args.step),
    ]
    if args.locked:
        command += [
            "--trajectory-route-slide-pull-position-only-route-indices",
            "54",
        ]
    return command


champion.trial.base.policy_command = policy_command


if __name__ == "__main__":
    champion.trial.base.main()
