#!/usr/bin/env python3
"""Ten-seed body-route ablation without unstable carried-tip subsystems."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase471_rlbench_put_handle_only_body_route_trainheldout10"
runner.PORT_BASE = 20460
runner.DISPLAY_BASE = 3560
parent_policy_command = runner.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = parent_policy_command(task, port)
    disabled = {
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
        "--trajectory-route-put-direct-tip-alignment",
    }
    return [value for value in command if value not in disabled]


runner.policy_command = policy_command


if __name__ == "__main__":
    runner.main()
