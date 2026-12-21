#!/usr/bin/env python3
"""Extend, never shrink, RLBench action limits using successful train-only teacher actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text())
    if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unexpected manifest schema")
    teacher = [row for row in payload["episodes"] if int(row["episode_index"]) >= 6000]
    if len(teacher) < 8:
        raise ValueError("insufficient teacher trajectories")
    arrays = []
    for row in teacher:
        if row["split"] != "train" or row.get("origin_split") != "train":
            continue  # Internal train-heldout teacher trajectory is not a fit source.
        metadata = json.loads((Path(row["absolute_path"]) / "metadata.json").read_text())
        if (metadata.get("schema") != "sparseroute-wam.rlbench-teacher-distillation-demo.v1"
                or metadata.get("teacher_final_success") is not True
                or metadata.get("official_validation_used")
                or metadata.get("sealed_test_used")):
            raise ValueError("teacher safety source failed provenance checks")
        actions = np.load(Path(row["absolute_path"]) / "actions.npy")
        if actions.shape != (int(row["frames"]), 7):
            raise ValueError("teacher actions have unexpected shape")
        arrays.append(actions)
    if not arrays:
        raise ValueError("no train-only teacher actions")
    actions = np.concatenate(arrays)
    teacher_xyz = np.quantile(np.abs(actions[:, :3]), 0.999, axis=0)
    teacher_rotation = float(np.quantile(np.linalg.norm(actions[:, 3:6], axis=1), 0.999))
    original = payload["action_safety_contract"]
    updated = dict(original)
    updated["translation_abs_q999_xyz"] = np.maximum(
        np.asarray(original["translation_abs_q999_xyz"], dtype=np.float64),
        teacher_xyz,
    ).tolist()
    updated["rotation_norm_q999"] = max(float(original["rotation_norm_q999"]),
                                          teacher_rotation)
    updated["source"] = "original_train_split_plus_successful_trainonly_teacher_actions"
    updated["teacher_train_episodes"] = len(arrays)
    updated["official_validation_used"] = False
    updated["sealed_test_used"] = False
    derived = dict(payload)
    derived["action_safety_contract"] = updated
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(derived, indent=2))
    print(json.dumps({"output": str(args.output), "original_xyz": original["translation_abs_q999_xyz"],
                      "new_xyz": updated["translation_abs_q999_xyz"],
                      "original_rotation": original["rotation_norm_q999"],
                      "new_rotation": updated["rotation_norm_q999"],
                      "teacher_train_episodes": len(arrays)}))


if __name__ == "__main__":
    main()
