#!/usr/bin/env python3
"""Create a train-only teacher/student split without touching benchmark gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TASKS = {"pick_and_lift", "slide_cabinet_open"}
HELDOUT_SEEDS = {"pick_and_lift": 730007, "slide_cabinet_open": 730008}
TEACHER_SHA256 = "ac9a913a2d571df017e2a871644cda3b453538052c0f410b22265f844487cf63"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.base_manifest.read_text())
    if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unexpected base schema")
    original_train = {
        (row["task"], int(row["episode_index"])): row
        for row in payload["episodes"]
        if row["split"] == "train" and int(row["episode_index"]) < 64
    }
    rows = [row for row in payload["episodes"]
            if row["task"] not in TASKS or
            (row["split"] == "train" and int(row["episode_index"]) < 64) or
            (row["split"] not in {"train", "val"})]
    counts = {task: {"train": 0, "inner_val": 0} for task in TASKS}
    occupied = {(row["task"], int(row["episode_index"])) for row in rows}
    for path in sorted(args.teacher_root.glob("*/metadata.json")):
        episode = path.parent.resolve()
        meta = json.loads(path.read_text())
        if meta.get("schema") != "sparseroute-wam.rlbench-teacher-distillation-demo.v1":
            raise ValueError(f"unexpected teacher demo schema: {path}")
        task = meta["task"]
        if task not in TASKS or meta.get("split") != "train":
            raise ValueError(f"teacher demo is outside selected train tasks: {path}")
        source_index = int(meta["origin_train_episode_index"])
        seed = int(meta["origin_train_seed"])
        origin = original_train.get((task, source_index))
        if origin is None or seed != int(origin["seed"]) or seed != 730000 + source_index:
            raise ValueError(f"teacher source is not an optimization episode: {path}")
        if meta.get("teacher_final_success") is not True or meta.get("fixed_state_bank_used"):
            raise ValueError(f"teacher demo is not a clean successful rollout: {path}")
        if (meta.get("teacher_adapter_sha256") != TEACHER_SHA256
                or meta.get("student_inference_uses_teacher") is not False
                or meta.get("official_validation_used")
                or meta.get("sealed_test_used")):
            raise ValueError(f"teacher provenance violation: {path}")
        new_index = int(meta["episode_index"])
        frames = int(meta["frames"])
        if new_index != 6000 + source_index or (task, new_index) in occupied or frames < 14:
            raise ValueError(f"teacher episode index or length invalid: {path}")
        if np.load(episode / "actions.npy", mmap_mode="r").shape != (frames, 7):
            raise ValueError(f"teacher latent action shape invalid: {path}")
        if np.load(episode / "ee_pose.npy", mmap_mode="r").shape != (frames, 7):
            raise ValueError(f"teacher pose shape invalid: {path}")
        if np.load(episode / "qpos.npy", mmap_mode="r").shape != (frames, 8):
            raise ValueError(f"teacher state shape invalid: {path}")
        for folder in ("head_images", "left_wrist_images"):
            if len(list((episode / folder).glob("*.png"))) != frames:
                raise ValueError(f"teacher RGB sequence incomplete: {path}")
        heldout = seed == HELDOUT_SEEDS[task]
        counts[task]["inner_val" if heldout else "train"] += 1
        rows.append({
            "task": task,
            "variation": int(meta["variation"]),
            "episode_index": new_index,
            "frames": frames,
            "split": "val" if heldout else "train",
            "origin_split": "train",
            "relative_path": episode.name,
            "absolute_path": str(episode),
            "seed": seed,
            "min_training_timestep": 0,
            "augmentation": "successful_policy_teacher_distillation_trainonly",
            "origin_train_episode_index": source_index,
        })
        occupied.add((task, new_index))
    if any(value["train"] < 4 or value["inner_val"] != 1 for value in counts.values()):
        raise ValueError(f"insufficient teacher train/inner validation coverage: {counts}")
    derived = dict(payload)
    derived["episodes"] = rows
    derived["task_episode_counts"] = {
        task: sum(row["task"] == task for row in rows) for task in payload["tasks"]
    }
    derived["training_augmentation"] = {
        "kind": "successful_policy_teacher_distillation_trainonly",
        "teacher_counts": counts,
        "teacher_inner_val_seeds": HELDOUT_SEEDS,
        "original_train_episode_indices": [0, 63],
        "original_offline_val_used_for_training": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "teacher_in_student_inference": False,
        "normalization": "unchanged_frozen_train_statistics",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(derived, indent=2))
    print(json.dumps({"output": str(args.output), "teacher_counts": counts,
                      "total_episodes": len(rows)}))


if __name__ == "__main__":
    main()
