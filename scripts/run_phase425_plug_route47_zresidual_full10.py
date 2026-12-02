#!/usr/bin/env python3
"""Full regression for route-47-only plug depth and vertical residual."""

from __future__ import annotations

import run_phase354_plug_sparse_rank1_gate_full10 as trial


trial.base.OUT = trial.base.ROOT / "results/phase425_rlbench_plug_route47_zresidual_full10"
trial.base.SEEDS = tuple(range(730080, 730090))
trial.base.PARALLEL = 3
trial.base.PORT_BASE = 19720
trial.base.DISPLAY_BASE = 2860
base_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-plug-terminal-extension",
        "0.002",
        "--trajectory-route-plug-insertion-dwell-steps",
        "12",
        "--trajectory-route-plug-contact-margin-route-indices",
        "47",
        "--trajectory-route-plug-endpoint-delta",
        "0.0",
        "0.0",
        "-0.0004",
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
