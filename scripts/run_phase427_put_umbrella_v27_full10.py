#!/usr/bin/env python3
"""Strict non-debug full10 evaluation for the latest PutUmbrella route."""

from __future__ import annotations

import run_phase245_champion6_trainheldout as base


base.OUT = base.ROOT / "results/phase427_rlbench_put_umbrella_v27_full10"
base.TASKS = ("put_umbrella_in_umbrella_stand",)
base.SEEDS = tuple(range(730080, 730090))
base.PARALLEL = 2
base.PORT_BASE = 19740
base.DISPLAY_BASE = 2880
base_policy_command = base.policy_command


def policy_command(task: str, port: int) -> list[str]:
    return base_policy_command(task, port) + [
        "--trajectory-route-contact-dwells",
        "--trajectory-route-put-release-guard",
        "--trajectory-route-put-release-height-calibration",
        "--trajectory-route-put-release-matched-geometry",
        "--trajectory-route-umbrella-grasp-alignment",
        "--trajectory-route-umbrella-attachment-retry",
        "--trajectory-route-put-grasp-transform-compensation",
        "-0.040815",
        "-0.028306",
        "-0.073352",
        "--trajectory-route-put-preclose-reach-gate",
        "0.015",
        "--trajectory-route-put-release-visual-height-only",
        "--trajectory-route-put-online-tip-servo",
        "--trajectory-route-put-carry-tip-memory",
    ]


base.policy_command = policy_command


if __name__ == "__main__":
    base.main()
