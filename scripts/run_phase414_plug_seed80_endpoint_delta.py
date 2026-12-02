#!/usr/bin/env python3
"""Probe a bounded PlugCharger endpoint residual on train-heldout seed 730080."""

from __future__ import annotations

import argparse

import run_phase354_plug_sparse_rank1_gate_full10 as trial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--display", required=True, type=int)
    parser.add_argument("--delta", required=True, nargs=3, type=float)
    args = parser.parse_args()

    trial.base.OUT = (
        trial.base.ROOT / f"results/phase414_rlbench_plug_seed80_{args.tag}"
    )
    trial.base.SEEDS = (730080,)
    trial.base.PARALLEL = 1
    trial.base.PORT_BASE = args.port
    trial.base.DISPLAY_BASE = args.display
    base_policy_command = trial.base.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        return base_policy_command(task, port) + [
            "--trajectory-route-plug-endpoint-delta",
            *(f"{value:.9f}" for value in args.delta),
        ]

    trial.base.policy_command = policy_command
    trial.base.main()


if __name__ == "__main__":
    main()
