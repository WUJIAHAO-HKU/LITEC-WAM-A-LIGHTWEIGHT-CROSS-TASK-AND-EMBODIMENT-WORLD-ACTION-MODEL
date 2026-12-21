#!/usr/bin/env python3
"""Append validated train-seed expert-recovery demos to a frozen RLBench split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument(
        "--recovery-root", type=Path, action="append", required=True,
        help="Recovery directory; repeat to combine train-only tasks in one manifest.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-episodes", type=int, default=1)
    parser.add_argument("--exclude-start-perturb-task", action="append", default=[])
    parser.add_argument("--exclude-onpolicy-task", action="append", default=[])
    parser.add_argument("--exclude-legacy-onpolicy", action="store_true")
    parser.add_argument("--only-contextual-prefix-steps", type=int, action="append", default=[])
    parser.add_argument("--max-recovery-origin-index", type=int, default=63)
    parser.add_argument(
        "--exclude-recovery-origin-index", type=int, action="append", default=[],
        help="Keep specified train-source episodes out of this derived training manifest.",
    )
    args = parser.parse_args()
    if not 0 <= args.max_recovery_origin_index <= 63:
        raise ValueError("maximum recovery origin must be a train episode index")
    if any(not 0 <= index <= 63 for index in args.exclude_recovery_origin_index):
        raise ValueError("excluded recovery origins must be train episode indices")
    payload = json.loads(args.base_manifest.read_text())
    if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported base manifest")
    unknown_exclusions = (
        set(args.exclude_start_perturb_task) | set(args.exclude_onpolicy_task)
    ) - set(payload["tasks"])
    if unknown_exclusions:
        raise ValueError(f"unknown excluded tasks: {sorted(unknown_exclusions)}")
    base_train = {
        (row["task"], int(row["episode_index"])): row
        for row in payload["episodes"] if row["split"] == "train"
    }
    occupied = {
        (row["task"], int(row["episode_index"])) for row in payload["episodes"]
    }
    added = []
    metadata_paths = sorted({
        path.resolve()
        for root in args.recovery_root
        for path in root.glob("*/metadata.json")
    })
    for metadata_path in metadata_paths:
        path = metadata_path.parent.resolve()
        metadata = json.loads(metadata_path.read_text())
        schema = metadata.get("schema")
        if schema not in {
            "sparseroute-wam.rlbench-expert-recovery-demo.v1",
            "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1",
            "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1",
        }:
            raise ValueError(f"unexpected recovery demo schema: {metadata_path}")
        if schema in {
            "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1",
            "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1",
        }:
            if not 1 <= int(metadata.get("onpolicy_prefix_steps", 0)) <= 360:
                raise ValueError(f"invalid on-policy prefix length: {path}")
            if metadata.get("onpolicy_prefix_success") is not False:
                raise ValueError(f"on-policy source already succeeded: {path}")
            if metadata.get("onpolicy_prefix_error") is not None:
                raise ValueError(f"on-policy source had an error: {path}")
            adapter_hash = str(metadata.get("behavior_adapter_sha256", ""))
            if len(adapter_hash) != 64 or any(c not in "0123456789abcdef" for c in adapter_hash):
                raise ValueError(f"invalid behavior adapter hash: {path}")
        task = str(metadata["task"])
        if (
            schema == "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1"
            and args.exclude_legacy_onpolicy
        ):
            continue
        if (
            schema == "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1"
            and args.only_contextual_prefix_steps
            and int(metadata["onpolicy_prefix_steps"]) not in args.only_contextual_prefix_steps
        ):
            continue
        if (
            schema == "sparseroute-wam.rlbench-expert-recovery-demo.v1"
            and task in args.exclude_start_perturb_task
        ) or (
            schema in {
                "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1",
                "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1",
            }
            and task in args.exclude_onpolicy_task
        ):
            continue
        source_index = int(metadata["origin_train_episode_index"])
        if source_index > args.max_recovery_origin_index or source_index in args.exclude_recovery_origin_index:
            continue
        new_index = int(metadata["episode_index"])
        origin = base_train.get((task, source_index))
        if origin is None or not 0 <= source_index <= 63:
            raise ValueError(f"recovery demo has no allowed train source: {path}")
        if metadata.get("split") != "train" or not metadata.get("expert_final_success"):
            raise ValueError(f"recovery demo is not a successful train example: {path}")
        if metadata.get("official_validation_used") or metadata.get("sealed_test_used"):
            raise ValueError(f"recovery demo violates split isolation: {path}")
        if int(metadata["origin_train_seed"]) != int(origin["seed"]):
            raise ValueError(f"recovery demo seed mismatch: {path}")
        if int(metadata["variation"]) != int(origin["variation"]):
            raise ValueError(f"recovery demo variation mismatch: {path}")
        if (task, new_index) in occupied or new_index < 1000:
            raise ValueError(f"recovery demo episode index collides: {path}")
        frames = int(metadata["frames"])
        if frames < 14:
            raise ValueError(f"recovery demo too short: {path}")
        first_training_timestep = int(metadata.get("min_training_timestep", 0))
        if schema == "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1":
            if (
                metadata.get("contextual_history_preserved") is not True
                or first_training_timestep != int(metadata["onpolicy_prefix_steps"])
                or int(metadata.get("expert_recovery_frames", 0)) < 9
                or frames != first_training_timestep + int(metadata["expert_recovery_frames"])
            ):
                raise ValueError(f"invalid contextual recovery history: {path}")
        elif first_training_timestep != 0:
            raise ValueError(f"unexpected training start frame: {path}")
        if np.load(path / "actions.npy", mmap_mode="r").shape != (frames, 7):
            raise ValueError(f"bad recovery actions: {path}")
        if np.load(path / "ee_pose.npy", mmap_mode="r").shape != (frames, 7):
            raise ValueError(f"bad recovery EE pose: {path}")
        if np.load(path / "qpos.npy", mmap_mode="r").shape != (frames, 8):
            raise ValueError(f"bad recovery robot state: {path}")
        for folder in ("head_images", "left_wrist_images"):
            if len(list((path / folder).glob("*.png"))) != frames:
                raise ValueError(f"bad recovery RGB sequence: {path / folder}")
        occupied.add((task, new_index))
        added.append({
            "task": task,
            "variation": int(metadata["variation"]),
            "episode_index": new_index,
            "frames": frames,
            "split": "train",
            "relative_path": path.name,
            "absolute_path": str(path),
            "seed": int(origin["seed"]),
            "min_training_timestep": first_training_timestep,
            "augmentation": (
                "real_simulator_scripted_expert_with_onpolicy_context"
                if schema == "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1"
                else "real_simulator_scripted_expert_from_onpolicy_train_state"
                if schema == "sparseroute-wam.rlbench-onpolicy-recovery-demo.v1"
                else "real_simulator_scripted_expert_from_perturbed_train_start"
            ),
            "origin_train_episode_index": source_index,
        })
    if len(added) < args.min_episodes:
        raise ValueError(f"only {len(added)} validated recovery episodes; need {args.min_episodes}")
    derived = dict(payload)
    derived["episodes"] = list(payload["episodes"]) + added
    counts = dict(payload["task_episode_counts"])
    for row in added:
        counts[row["task"]] += 1
    derived["task_episode_counts"] = counts
    kind_counts = {
        kind: sum(row["augmentation"] == kind for row in added)
        for kind in sorted({row["augmentation"] for row in added})
    }
    derived["training_augmentation"] = {
        "kind": "real_simulator_expert_recovery",
        "source_split": "train_only",
        "source_episode_indices": [0, 63],
        "added_episodes": len(added),
        "kind_counts": kind_counts,
        "official_validation_used": False,
        "sealed_test_used": False,
        "inference_route_added": False,
        "normalization": "unchanged_frozen_train_statistics",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(derived, indent=2))
    print(json.dumps({"derived_manifest": str(args.output), "added_train_episodes": len(added),
                      "total_episodes": len(derived["episodes"]), "per_task_counts": counts}))


if __name__ == "__main__":
    main()
