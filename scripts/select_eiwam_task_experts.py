#!/usr/bin/env python3
"""Select a shared or task-isolated EI-WAM adapter independently per task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
)
STRICT_KEY = "joint_0.05_gripper_0.0005"


def metrics(path: Path, task: str) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = payload["results"]["1.0"]
    proxy = result["offline_replay_proxy_by_task"][task][STRICT_KEY]
    deployment_proxy = result["offline_replay_proxy_by_task"][task][
        "joint_0.08_gripper_0.001"
    ]
    task_error = result["by_task"][task]
    return {
        "episode_95pct_first_step_pass_rate": float(
            proxy["episode_95pct_first_step_pass_rate"]
        ),
        "first_step_window_pass_rate": float(proxy["first_step_window_pass_rate"]),
        "mean_episode_first_step_pass_rate": float(
            proxy["mean_episode_first_step_pass_rate"]
        ),
        "normalized_first_joint_mae": float(
            task_error["normalized_first_joint_mae"]
        ),
        "episode_95pct_first_step_pass_rate_0.08": float(
            deployment_proxy["episode_95pct_first_step_pass_rate"]
        ),
        "first_step_window_pass_rate_0.08": float(
            deployment_proxy["first_step_window_pass_rate"]
        ),
    }


def score(row: dict[str, object]) -> tuple[float, ...]:
    value = row["metrics"]
    assert isinstance(value, dict)
    return (
        float(value["episode_95pct_first_step_pass_rate_0.08"]),
        float(value["first_step_window_pass_rate_0.08"]),
        float(value["episode_95pct_first_step_pass_rate"]),
        float(value["first_step_window_pass_rate"]),
        float(value["mean_episode_first_step_pass_rate"]),
        -float(value["normalized_first_joint_mae"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shared-dir",
        type=Path,
        default=Path("results/phase54_eiwam_arx5_full_sweep_selection"),
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase55_eiwam_task_expert_selection"),
    )
    args = parser.parse_args()

    shared_adapter = args.shared_dir / "adapter_selected.pt"
    shared_evaluation = args.shared_dir / "strict_val_selected_8192.json"
    if not shared_adapter.is_file() or not shared_evaluation.is_file():
        raise FileNotFoundError("shared adapter or authoritative evaluation is missing")

    report: dict[str, object] = {
        "schema": "sparseroute-wam.ei-arx5-task-expert-selection.v1",
        "strict_proxy": STRICT_KEY,
        "selection_policy": (
            "maximize deployment-aligned 0.08-rad episode-95/window pass, then "
            "0.05-rad strict pass and normalized first-joint MAE"
        ),
        "tasks": {},
    }
    task_map: dict[str, str] = {}
    for task in TASKS:
        candidates: list[dict[str, object]] = [
            {
                "name": "shared",
                "adapter": str(shared_adapter),
                "evaluation": str(shared_evaluation),
                "metrics": metrics(shared_evaluation, task),
            }
        ]
        directories = list(
            args.results_root.glob(f"phase55v3_eiwam_{task}_*_s2000")
        ) + list(args.results_root.glob(f"phase56_eiwam_{task}_*_s2000"))
        if task == "wipe_the_table":
            directories += list(
                args.results_root.glob("phase60_eiwam_wipe_*_s2500")
            )
        for directory in sorted(directories):
            adapter = directory / "adapter_best_firststep.pt"
            evaluation = directory / "strict_val_4096.json"
            if adapter.is_file() and evaluation.is_file():
                candidates.append(
                    {
                        "name": directory.name,
                        "adapter": str(adapter),
                        "evaluation": str(evaluation),
                        "metrics": metrics(evaluation, task),
                    }
                )
        selected = max(candidates, key=score)
        task_map[task] = str(selected["adapter"])
        report["tasks"][task] = {
            "selected": selected["name"],
            "selected_adapter": selected["adapter"],
            "candidates": candidates,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "task_adapter_map.json").write_text(
        json.dumps(task_map, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
