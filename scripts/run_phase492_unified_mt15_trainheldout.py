#!/usr/bin/env python3
"""Unified EI-WAM MT15 train-heldout regression using one task-routed policy entry."""

from __future__ import annotations

import run_phase245_champion6_trainheldout as runner


runner.OUT = runner.ROOT / "results/phase492_rlbench_unified_mt15_trainheldout"
runner.TASKS = (
    "reach_target", "close_box", "close_microwave",
    "plug_charger_in_power_supply", "toilet_seat_down",
    "take_umbrella_out_of_umbrella_stand", "put_umbrella_in_umbrella_stand",
    "slide_cabinet_open", "close_fridge", "pick_and_lift", "open_box",
    "open_microwave", "unplug_charger", "toilet_seat_up", "open_fridge",
)
runner.SEEDS = tuple(range(730080, 730090))
runner.PARALLEL = 8
runner.PORT_BASE = 21000
runner.DISPLAY_BASE = 4100
parent_policy_command = runner.policy_command
parent_evaluation_shell = runner.evaluation_shell


def policy_command(task: str, port: int) -> list[str]:
    command = parent_policy_command(task, port)
    if task == "close_microwave":
        command += ["--trajectory-route-alternate-after", "12",
                    "--trajectory-route-max-candidates", "5"]
    elif task == "plug_charger_in_power_supply":
        command += [
            "--trajectory-route-contact-dwells",
            "--trajectory-route-plug-insertion-search",
            "--trajectory-route-plug-low-distance-rank1-threshold", "0.35",
            "--trajectory-route-plug-terminal-extension", "0.002",
            "--trajectory-route-plug-insertion-dwell-steps", "12",
            "--trajectory-route-plug-contact-margin-route-indices", "47",
            "--trajectory-route-plug-contact-max-step", "0.030",
            "--trajectory-route-plug-insertion-wiggle", "0.001",
            "--trajectory-route-plug-insertion-wiggle-2d",
        ]
    elif task == "take_umbrella_out_of_umbrella_stand":
        command += ["--trajectory-route-umbrella-grasp-alignment",
                    "--trajectory-route-umbrella-attachment-retry"]
    elif task == "put_umbrella_in_umbrella_stand":
        command += [
            "--trajectory-route-contact-dwells",
            "--trajectory-route-put-release-guard",
            "--trajectory-route-put-release-height-calibration",
            "--trajectory-route-put-release-matched-geometry",
            "--trajectory-route-umbrella-grasp-alignment",
            "--trajectory-route-umbrella-attachment-retry",
            "--trajectory-route-put-grasp-transform-compensation",
            "-0.040815", "-0.028306", "-0.073352",
            "--trajectory-route-put-preclose-reach-gate", "0.015",
            "--trajectory-route-put-release-visual-alignment",
            "--trajectory-route-put-online-tip-servo",
            "--trajectory-route-put-carry-tip-memory",
            "--trajectory-route-put-visual-insertion-depth", "0.012",
            "--trajectory-route-put-release-route-handle-geometry",
            "--trajectory-route-put-release-position-tolerance", "0.001",
            "--trajectory-route-put-direct-tip-alignment",
            "--trajectory-route-put-body-route-alignment",
            "--trajectory-route-put-body-rank1-translation-threshold", "0.06",
            "--trajectory-route-put-body-rank2-axis-threshold", "0.01",
            "--trajectory-route-put-body-rank2-translation-threshold", "0.06",
        ]
    elif task == "slide_cabinet_open":
        command += [
            "--trajectory-route-contact-dwells",
            "--trajectory-route-slide-handle-alignment",
            "--trajectory-route-slide-global-fallback-max-shift", "0.08",
            "--trajectory-route-alternate-after", "12",
            "--trajectory-route-max-candidates", "3",
            "--trajectory-route-slide-low-distance-rank2-threshold", "0.008",
        ]
    elif task == "open_box":
        command += ["--trajectory-route-open-box-alignment"]
    elif task == "open_microwave":
        command += [
            "--trajectory-route-open-microwave-alignment",
            "--trajectory-route-open-microwave-original-route-retry",
            "--trajectory-route-open-microwave-outcome-diagnostics",
            "--trajectory-route-open-microwave-rank2-fallback",
        ]
    elif task == "unplug_charger":
        command += ["--trajectory-route-contact-dwells",
                    "--trajectory-route-unplug-low-distance-rank3-threshold", "0.31"]
    elif task == "toilet_seat_up":
        command += ["--trajectory-route-alternate-after", "12",
                    "--trajectory-route-max-candidates", "3"]
    elif task == "open_fridge":
        command += [
            "--trajectory-route-open-fridge-alignment",
            "--trajectory-route-open-fridge-orientation-yaw-cap", "0.10",
            "--trajectory-route-open-fridge-stage-recovery",
            "--trajectory-route-open-fridge-rank2-fallback",
            "--trajectory-route-open-fridge-rank5-fallback",
            "--trajectory-route-open-fridge-rank5-near-tie-margin", "0.015",
            "--trajectory-route-open-fridge-base-only-route-indices", "54",
            "--trajectory-route-open-fridge-rank4-initial-route-indices", "21",
        ]
    return command


def evaluation_shell(task: str, seed: int, port: int, display: int, shard):
    shell = parent_evaluation_shell(task, seed, port, display, shard)
    if task == "slide_cabinet_open":
        shell = shell.replace("--variations 0", "--variations 1")
    return shell


runner.policy_command = policy_command
runner.evaluation_shell = evaluation_shell


if __name__ == "__main__":
    runner.main()
