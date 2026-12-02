#!/usr/bin/env python3
"""Probe longer closed-gripper settling at the 2 mm plug endpoint."""

from __future__ import annotations

import argparse

import run_phase415_plug_axial2mm_failures as trial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--display", required=True, type=int)
    args = parser.parse_args()

    trial.trial.base.OUT = (
        trial.trial.base.ROOT
        / f"results/phase418_rlbench_plug_seed80_axial2mm_dwell{args.steps}"
    )
    trial.trial.base.SEEDS = (730080,)
    trial.trial.base.PARALLEL = 1
    trial.trial.base.PORT_BASE = args.port
    trial.trial.base.DISPLAY_BASE = args.display
    base_policy_command = trial.trial.base.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        return base_policy_command(task, port) + [
            "--trajectory-route-plug-insertion-dwell-steps",
            str(args.steps),
        ]

    trial.trial.base.policy_command = policy_command
    trial.trial.base.main()


if __name__ == "__main__":
    main()
