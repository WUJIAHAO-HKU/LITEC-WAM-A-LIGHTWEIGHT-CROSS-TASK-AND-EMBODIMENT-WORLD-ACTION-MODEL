#!/usr/bin/env python3
"""One bounded Phase457 gravity-drop XY calibration worker."""

from __future__ import annotations

import argparse

import run_phase454_put_drop30_seed81 as base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--dx", type=float, required=True)
    parser.add_argument("--dy", type=float, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--display", type=int, required=True)
    args = parser.parse_args()

    debug = base.debug
    debug.OUT = debug.ROOT / f"results/phase457_rlbench_put_drop_grid/{args.name}"
    debug.PORT_BASE = args.port
    debug.DISPLAY_BASE = args.display
    parent_policy_command = debug.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        return parent_policy_command(task, port) + [
            "--trajectory-route-put-release-drop-xy-offset",
            str(args.dx), str(args.dy),
        ]

    debug.policy_command = policy_command
    debug.main()


if __name__ == "__main__":
    main()
