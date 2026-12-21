#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
    "water_the_flowers",
    "pick_out_the_green_blocks",
    "arrange_flowers",
)
KEY = "joint_0.08_gripper_0.002"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--ablation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    ablated = {}
    for task in TASKS:
        payload = json.loads((args.ablation_root / f"{task}.json").read_text(encoding="utf-8"))
        row = payload["results"]["1.0"]["offline_replay_proxy_by_task"][task][KEY]
        ablated[task] = {
            "episode_pass": row["episode_95pct_first_step_pass_rate"],
            "window_pass": row["first_step_window_pass_rate"],
        }

    rows = {}
    for task in TASKS:
        full = baseline["tasks"][task][KEY]
        rows[task] = {
            "full": full,
            "low_rank_residuals_zeroed": ablated[task],
            "episode_pass_delta_percentage_points": 100.0 * (
                full["episode_pass"] - ablated[task]["episode_pass"]
            ),
        }
    full_macro = sum(rows[t]["full"]["episode_pass"] for t in TASKS) / len(TASKS)
    zero_macro = sum(
        rows[t]["low_rank_residuals_zeroed"]["episode_pass"] for t in TASKS
    ) / len(TASKS)
    result = {
        "schema": "ei-wam.phase1402-arx5-lowrank-adapter-ablation.v1",
        "protocol": {
            "benchmark": "RoboChallenge ARX5 offline validation replay",
            "tasks": list(TASKS),
            "metric": "episode-95 first-step pass at 0.08 rad / 0.002 m",
            "single_component_change": (
                "zero only the three low-rank residual up-projections; retain "
                "the observation/action codecs required by the ARX5 contract"
            ),
        },
        "tasks": rows,
        "macro": {
            "full": full_macro,
            "low_rank_residuals_zeroed": zero_macro,
            "delta_percentage_points": 100.0 * (full_macro - zero_macro),
        },
        "boundary": (
            "This is an offline held-out replay proxy, not hardware task success. "
            "Removing the complete embodiment interface is undefined because the "
            "LIBERO backbone and ARX5 use different observation and action contracts."
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
