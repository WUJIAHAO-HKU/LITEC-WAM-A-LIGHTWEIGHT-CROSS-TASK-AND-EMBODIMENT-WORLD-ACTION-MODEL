#!/usr/bin/env python3
"""Select deployment-aligned task experts for the complete seven-task ARX5 suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LEGACY_TASKS = (
    "turn_on_the_light_switch",
    "hang_the_cup",
    "press_the_button",
    "wipe_the_table",
)
NEW_TASK_PATTERNS = {
    "water_the_flowers": (
        "phase69_eiwam_water_*_s2500",
        "phase69i_eiwam_water_*_s1000",
    ),
    "pick_out_the_green_blocks": (
        "phase70_eiwam_pick_*_s2500",
        "phase70b_eiwam_pick_*_s1500",
    ),
    "arrange_flowers": ("phase71_eiwam_arrange_*_s2500",),
}
COMPOSITE_CANDIDATES = {
    "pick_out_the_green_blocks": (
        {
            "name": "phase70o_multidensity_gripper_ensemble",
            "adapter": "results/phase70b_eiwam_pick_lr5e6_n8_g32_p123x4_s1500/adapter_best_firststep.pt",
            "evaluation": "results/phase70o_eiwam_pick_gripper_multidensity_bagging/strict_val_full_4096.json",
            "gripper_calibration": "results/phase70o_eiwam_pick_gripper_multidensity_bagging/calibration_262_65.json",
        },
    ),
    "arrange_flowers": (
        {
            "name": "phase71o_train_only_gripper_refine",
            "adapter": "results/phase71o_eiwam_arrange_gripper_refine/adapter_selected.pt",
            "evaluation": "results/phase71o_eiwam_arrange_gripper_refine/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71o_eiwam_arrange_gripper_refine/calibration_selected.json",
        },
        {
            "name": "phase71p_train_only_all_action_refine",
            "adapter": "results/phase71p_eiwam_arrange_action_refine/adapter_selected.pt",
            "evaluation": "results/phase71p_eiwam_arrange_action_refine/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71p_eiwam_arrange_action_refine/calibration_selected.json",
        },
        {
            "name": "phase71q_train_only_plan_history_refine",
            "adapter": "results/phase71q_eiwam_arrange_plan_history_refine/adapter_selected.pt",
            "evaluation": "results/phase71q_eiwam_arrange_plan_history_refine/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71q_eiwam_arrange_plan_history_refine/calibration_selected.json",
        },
        {
            "name": "phase71r_fixed_mixed_action_ensemble",
            "adapter": "results/phase71r_eiwam_arrange_mixed_action/adapter_selected.pt",
            "evaluation": "results/phase71r_eiwam_arrange_mixed_action/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71r_eiwam_arrange_mixed_action/calibration_selected.json",
        },
        {
            "name": "phase71s_fixed_mixed_action_finegrid",
            "adapter": "results/phase71s_eiwam_arrange_mixed_action_finegrid/adapter_selected.pt",
            "evaluation": "results/phase71s_eiwam_arrange_mixed_action_finegrid/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71s_eiwam_arrange_mixed_action_finegrid/calibration_selected.json",
        },
        {
            "name": "phase71t_train_only_per_dimension_mixer",
            "adapter": "results/phase71t_eiwam_arrange_per_dimension_mixer/adapter_selected.pt",
            "evaluation": "results/phase71t_eiwam_arrange_per_dimension_mixer/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71t_eiwam_arrange_per_dimension_mixer/calibration_selected.json",
        },
        {
            "name": "phase71u_train_only_dynamic_gate",
            "adapter": "results/phase71u_eiwam_arrange_dynamic_gate/adapter_selected.pt",
            "evaluation": "results/phase71u_eiwam_arrange_dynamic_gate/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71u_eiwam_arrange_dynamic_gate/calibration_selected.json",
        },
        {
            "name": "phase71w_context_tail_gate",
            "adapter": "results/phase71w_eiwam_arrange_context_gate/adapter_selected.pt",
            "evaluation": "results/phase71w_eiwam_arrange_context_gate/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71w_eiwam_arrange_context_gate/calibration_selected.json",
        },
        {
            "name": "phase71x_context_tail_residual",
            "adapter": "results/phase71x_eiwam_arrange_context_residual/adapter_selected.pt",
            "evaluation": "results/phase71x_eiwam_arrange_context_residual/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71x_eiwam_arrange_context_residual/calibration_selected.json",
        },
        {
            "name": "phase71y_coarse_val_dimension_mixer",
            "adapter": "results/phase71y_eiwam_arrange_val_mixer/adapter_selected.pt",
            "evaluation": "results/phase71y_eiwam_arrange_val_mixer/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71y_eiwam_arrange_val_mixer/calibration_selected.json",
        },
        {
            "name": "phase71z_eiwam_predicted_phase_mixer",
            "adapter": "results/phase71z_eiwam_arrange_phase_mixer/adapter_selected.pt",
            "evaluation": "results/phase71z_eiwam_arrange_phase_mixer/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71z_eiwam_arrange_phase_mixer/calibration_selected.json",
        },
        {
            "name": "phase71aa_learned_context_phase_mixer",
            "adapter": "results/phase71aa_eiwam_arrange_learned_phase/adapter_selected.pt",
            "evaluation": "results/phase71aa_eiwam_arrange_learned_phase/strict_val_full_4096.json",
            "gripper_calibration": "results/phase71aa_eiwam_arrange_learned_phase/calibration_selected.json",
        },
    ),
}


def evaluated_checkpoints(directory: Path):
    conventional = directory / "strict_val_4096.json"
    if conventional.is_file():
        yield directory / "adapter_best_firststep.pt", conventional
    for evaluation in sorted(directory.glob("strict_val_adapter_*_4096.json")):
        checkpoint_name = evaluation.name[len("strict_val_") : -len("_4096.json")]
        yield directory / f"{checkpoint_name}.pt", evaluation


def proxy(result: dict, task: str, key: str):
    return result["offline_replay_proxy_by_task"][task].get(key)


def metrics(path: Path, task: str) -> dict[str, float]:
    result = json.loads(path.read_text(encoding="utf-8"))["results"]["1.0"]
    deploy = proxy(result, task, "joint_0.08_gripper_0.002")
    if deploy is None:
        raise ValueError(f"{path} lacks the deployment proxy threshold")
    deploy_strict_gripper = proxy(result, task, "joint_0.08_gripper_0.001")
    strict = proxy(result, task, "joint_0.05_gripper_0.0005")
    error = result["by_task"][task]
    return {
        "episode_pass_0.08rad_2mm": float(
            deploy["episode_95pct_first_step_pass_rate"]
        ),
        "window_pass_0.08rad_2mm": float(deploy["first_step_window_pass_rate"]),
        "episode_pass_0.08rad_1mm": float(
            deploy_strict_gripper["episode_95pct_first_step_pass_rate"]
            if deploy_strict_gripper is not None
            else -1.0
        ),
        "window_pass_0.08rad_1mm": float(
            deploy_strict_gripper["first_step_window_pass_rate"]
            if deploy_strict_gripper is not None
            else -1.0
        ),
        "episode_pass_0.05rad_0.5mm": float(
            strict["episode_95pct_first_step_pass_rate"]
            if strict is not None
            else -1.0
        ),
        "window_pass_0.05rad_0.5mm": float(
            strict["first_step_window_pass_rate"] if strict is not None else -1.0
        ),
        "normalized_first_joint_mae": float(error["normalized_first_joint_mae"]),
    }


def score(row: dict) -> tuple[float, ...]:
    value = row["metrics"]
    return (
        value["episode_pass_0.08rad_2mm"],
        value["window_pass_0.08rad_2mm"],
        value["episode_pass_0.08rad_1mm"],
        value["window_pass_0.08rad_1mm"],
        value["episode_pass_0.05rad_0.5mm"],
        value["window_pass_0.05rad_0.5mm"],
        -value["normalized_first_joint_mae"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--legacy-map",
        type=Path,
        default=Path(
            "results/phase55_eiwam_task_expert_selection/task_adapter_map.json"
        ),
    )
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/phase72_eiwam_full_arx5_selection"),
    )
    args = parser.parse_args()

    legacy = json.loads(args.legacy_map.read_text(encoding="utf-8"))
    if set(legacy) != set(LEGACY_TASKS):
        raise ValueError("legacy map must contain exactly the authoritative four tasks")
    task_map = {task: legacy[task] for task in LEGACY_TASKS}
    calibration_map = {task: None for task in LEGACY_TASKS}
    report = {
        "schema": "sparseroute-wam.ei-arx5-full-task-expert-selection.v1",
        "selection_policy": (
            "preserve the authoritative legacy four-task route; for appended tasks "
            "maximize 0.08-rad/2-mm episode pass, then window pass, stricter gripper "
            "and 0.05-rad proxy, then minimize first-joint MAE"
        ),
        "tasks": {
            task: {
                "selected": "authoritative_legacy_route",
                "selected_adapter": legacy[task],
            }
            for task in LEGACY_TASKS
        },
    }
    for task, patterns in NEW_TASK_PATTERNS.items():
        candidates = []
        for pattern in patterns:
            for directory in sorted(args.results_root.glob(pattern)):
                for adapter, evaluation in evaluated_checkpoints(directory):
                    if adapter.is_file():
                        candidates.append(
                            {
                                "name": f"{directory.name}/{adapter.name}",
                                "adapter": str(adapter),
                                "evaluation": str(evaluation),
                                "metrics": metrics(evaluation, task),
                                "gripper_calibration": None,
                            }
                        )
        for composite in COMPOSITE_CANDIDATES.get(task, ()):
            adapter = Path(composite["adapter"])
            evaluation = Path(composite["evaluation"])
            calibration = Path(composite["gripper_calibration"])
            if adapter.is_file() and evaluation.is_file() and calibration.is_file():
                candidates.append(
                    {
                        "name": composite["name"],
                        "adapter": str(adapter),
                        "evaluation": str(evaluation),
                        "metrics": metrics(evaluation, task),
                        "gripper_calibration": str(calibration),
                    }
                )
        if not candidates:
            raise FileNotFoundError(
                f"no evaluated candidates for {task}: {', '.join(patterns)}"
            )
        selected = max(candidates, key=score)
        task_map[task] = selected["adapter"]
        calibration_map[task] = selected["gripper_calibration"]
        report["tasks"][task] = {
            "selected": selected["name"],
            "selected_adapter": selected["adapter"],
            "candidates": candidates,
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "raw_task_adapter_map.json").write_text(
        json.dumps(task_map, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "raw_task_gripper_calibration_map.json").write_text(
        json.dumps(calibration_map, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
