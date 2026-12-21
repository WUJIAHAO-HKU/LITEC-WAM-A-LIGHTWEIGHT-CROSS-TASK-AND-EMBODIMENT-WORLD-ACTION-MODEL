#!/usr/bin/env python3
"""Probe sub-millimetre Z residuals around the 2 mm plug extension."""

from __future__ import annotations

import argparse

import run_phase415_plug_axial2mm_failures as trial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--display", required=True, type=int)
    parser.add_argument("--z-delta", required=True, type=float)
    args = parser.parse_args()

    trial.trial.base.OUT = (
        trial.trial.base.ROOT
        / f"results/phase417_rlbench_plug_seed80_axial2mm_{args.tag}"
    )
    trial.trial.base.SEEDS = (730080,)
    trial.trial.base.PARALLEL = 1
    trial.trial.base.PORT_BASE = args.port
    trial.trial.base.DISPLAY_BASE = args.display
    base_policy_command = trial.trial.base.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        return base_policy_command(task, port) + [
            "--trajectory-route-plug-endpoint-delta",
            "0.0",
            "0.0",
            f"{args.z_delta:.9f}",
        ]

    trial.trial.base.policy_command = policy_command
    trial.trial.base.main()


if __name__ == "__main__":
    main()
