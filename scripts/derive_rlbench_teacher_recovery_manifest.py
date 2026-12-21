#!/usr/bin/env python3
"""Add train-only on-policy expert recoveries to a clean teacher manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TASKS = {"pick_and_lift", "slide_cabinet_open"}
RECOVERY_KIND = "real_simulator_scripted_expert_with_onpolicy_context"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-manifest", type=Path, required=True)
    parser.add_argument("--recovery-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    teacher = json.loads(args.teacher_manifest.read_text())
    recovery = json.loads(args.recovery_manifest.read_text())
    if teacher.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported teacher manifest")
    if recovery.get("schema") != teacher["schema"]:
        raise ValueError("mismatched recovery manifest")
    if teacher["tasks"] != recovery["tasks"]:
        raise ValueError("task vocabularies differ")
    if teacher["normalization"] != recovery["normalization"]:
        raise ValueError("frozen train normalizers differ")
    if teacher["training_augmentation"].get("official_validation_used"):
        raise ValueError("teacher manifest used official validation")
    if recovery["training_augmentation"].get("official_validation_used"):
        raise ValueError("recovery manifest used official validation")

    rows = list(teacher["episodes"])
    keys = {(row["task"], int(row["episode_index"])) for row in rows}
    counts = {task: 0 for task in TASKS}
    for row in recovery["episodes"]:
        if row.get("augmentation") != RECOVERY_KIND:
            continue
        if row["task"] not in TASKS:
            continue
        if row["split"] != "train":
            raise ValueError("selected recovery row is not train-only")
        if not 3000 <= int(row["episode_index"]) < 6000:
            raise ValueError("recovery index is outside reserved range")
        if not 0 <= int(row["origin_train_episode_index"]) <= 63:
            raise ValueError("recovery did not originate from optimization split")
        key = row["task"], int(row["episode_index"])
        if key in keys:
            raise ValueError(f"duplicate episode {key}")
        absolute = Path(row["absolute_path"])
        if not absolute.is_dir() or not (absolute / "metadata.json").is_file():
            raise FileNotFoundError(absolute)
        rows.append(row)
        keys.add(key)
        counts[row["task"]] += 1
    if min(counts.values()) < 1:
        raise ValueError(f"missing on-policy recoveries: {counts}")
    merged = dict(teacher)
    merged["episodes"] = rows
    merged["task_episode_counts"] = {
        task: sum(row["task"] == task for row in rows)
        for task in teacher["tasks"]
    }
    merged["training_augmentation"] = {
        "kind": "trainonly_teacher_success_plus_onpolicy_expert_recovery",
        "teacher_counts": teacher["training_augmentation"]["teacher_counts"],
        "onpolicy_recovery_counts": counts,
        "original_offline_val_used_for_training": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "teacher_in_student_inference": False,
        "normalization": "unchanged_frozen_train_statistics",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2))
    print(json.dumps({"output": str(args.output), "rows": len(rows),
                      "recovery_counts": counts}))


if __name__ == "__main__":
    main()
