#!/usr/bin/env python3
"""Test 2 mm axial margin plus 12-step settling on plug failures."""

from __future__ import annotations

import run_phase354_plug_sparse_rank1_gate_full10 as trial


trial.base.OUT = (
    trial.base.ROOT / "results/phase419_rlbench_plug_axial2mm_dwell12_failures"
)
trial.base.SEEDS = (730080, 730082, 730084, 730085, 730087, 730088, 730089)
trial.base.PARALLEL = 3
trial.base.PORT_BASE = 19650
trial.base.DISPLAY_BASE = 2790
base_policy_command = trial.base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-plug-terminal-extension",
        "0.002",
        "--trajectory-route-plug-insertion-dwell-steps",
        "12",
    ]


trial.base.policy_command = policy_command


if __name__ == "__main__":
    trial.base.main()
