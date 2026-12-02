#!/usr/bin/env python3
"""Build a deterministic demo-level LIBERO split and train-only action stats."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def split_rank(seed: int, suite: str, relative_path: str, demo_name: str) -> str:
    payload = f"{seed}|{suite}|{relative_path}|{demo_name}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def instruction_from_path(path: Path) -> str:
    name = re.sub(r"_demo$", "", path.stem)
    name = re.sub(r"^(KITCHEN|LIVING_ROOM|STUDY)_SCENE\d+_", "", name)
    return name.replace("_", " ").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object"])
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--train-per-task", type=int, default=40)
    parser.add_argument("--val-per-task", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    if args.train_per_task < 1 or args.val_per_task < 1:
        raise ValueError("train/val counts must be positive")

    demos: list[dict[str, object]] = []
    files: list[dict[str, object]] = []
    action_sum = np.zeros(6, dtype=np.float64)
    action_sq_sum = np.zeros(6, dtype=np.float64)
    action_min = np.full(6, np.inf, dtype=np.float64)
    action_max = np.full(6, -np.inf, dtype=np.float64)
    action_rows = 0
    gripper_counts: Counter[str] = Counter()
    train_phase_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    train_translation_norms: list[np.ndarray] = []
    train_rotation_norms: list[np.ndarray] = []
    train_task_instructions: set[str] = set()

    for suite in args.suites:
        suite_paths = sorted((root / suite).glob("*.hdf5"))
        if not suite_paths:
            raise FileNotFoundError(f"suite has no HDF5 files: {suite}")
        for path in suite_paths:
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(f"invalid source file: {path}")
            relative = path.relative_to(root).as_posix()
            with h5py.File(path, "r") as handle:
                demo_names = sorted(
                    handle["data"].keys(),
                    key=lambda name: split_rank(args.seed, suite, relative, name),
                )
                total = len(demo_names)
                if args.train_per_task + args.val_per_task >= total:
                    raise ValueError(f"not enough demos for test split: {relative}")
                split_names = {
                    "train": demo_names[: args.train_per_task],
                    "val": demo_names[
                        args.train_per_task : args.train_per_task + args.val_per_task
                    ],
                    "test": demo_names[args.train_per_task + args.val_per_task :],
                }
                if split_names["train"]:
                    train_task_instructions.add(instruction_from_path(path))
                for split, names in split_names.items():
                    for demo_name in names:
                        demo = handle["data"][demo_name]
                        actions = np.asarray(demo["actions"], dtype=np.float64)
                        if actions.ndim != 2 or actions.shape[1] != 7:
                            raise RuntimeError(f"invalid actions: {relative}:{demo_name}")
                        if not np.isfinite(actions).all():
                            raise RuntimeError(f"non-finite actions: {relative}:{demo_name}")
                        n = int(actions.shape[0])
                        demos.append(
                            {
                                "suite": suite,
                                "relative_path": relative,
                                "demo_name": demo_name,
                                "num_samples": n,
                                "split": split,
                            }
                        )
                        if split == "train":
                            continuous = actions[:, :6]
                            action_sum += continuous.sum(axis=0)
                            action_sq_sum += np.square(continuous).sum(axis=0)
                            action_min = np.minimum(action_min, continuous.min(axis=0))
                            action_max = np.maximum(action_max, continuous.max(axis=0))
                            action_rows += n
                            gripper_counts.update(map(str, np.unique(actions[:, 6]).tolist()))
                            previous_gripper = np.concatenate(
                                (actions[:1, 6], actions[:-1, 6]), axis=0
                            )
                            rewards = np.asarray(demo["rewards"], dtype=np.float64)
                            dones = np.asarray(demo["dones"], dtype=np.float64)
                            train_phase_rows.append(
                                (actions, previous_gripper, rewards, dones)
                            )
                            train_translation_norms.append(
                                np.linalg.norm(actions[:, :3], axis=-1)
                            )
                            train_rotation_norms.append(
                                np.linalg.norm(actions[:, 3:6], axis=-1)
                            )
            files.append(
                {
                    "suite": suite,
                    "relative_path": relative,
                    "bytes": path.stat().st_size,
                    "demo_count": total,
                }
            )

    mean = action_sum / action_rows
    variance = np.maximum(action_sq_sum / action_rows - np.square(mean), 0.0)
    std = np.sqrt(variance)
    if np.any(std <= 1e-6):
        raise RuntimeError(f"degenerate continuous action dimension: std={std.tolist()}")
    split_counts = Counter(str(entry["split"]) for entry in demos)
    translation_norm = np.concatenate(train_translation_norms)
    rotation_norm = np.concatenate(train_rotation_norms)
    translation_active = float(np.quantile(translation_norm, 0.25))
    translation_high = float(np.quantile(translation_norm, 0.75))
    rotation_high = float(np.quantile(rotation_norm, 0.75))
    phase_names = [
        "idle_or_precision",
        "free_translation",
        "rotation_dominant",
        "gripper_close",
        "closed_transport",
        "gripper_open",
        "terminal_settle",
        "mixed_motion",
    ]
    phase_counts: Counter[str] = Counter()
    for actions, previous_gripper, rewards, dones in train_phase_rows:
        translation = np.linalg.norm(actions[:, :3], axis=-1)
        rotation = np.linalg.norm(actions[:, 3:6], axis=-1)
        current_gripper = actions[:, 6]
        labels = np.zeros(actions.shape[0], dtype=np.int64)
        labels[translation >= translation_active] = 1
        labels[rotation >= rotation_high] = 2
        labels[(translation >= translation_high) & (rotation >= rotation_high)] = 7
        # LIBERO action convention: -1=open, +1=closed.
        labels[(current_gripper >= 0) & (translation >= translation_active)] = 4
        labels[(previous_gripper >= 0) & (current_gripper < 0)] = 5
        labels[(previous_gripper < 0) & (current_gripper >= 0)] = 3
        labels[(rewards > 0) | (dones > 0)] = 6
        phase_counts.update(phase_names[int(value)] for value in labels)
    canonical_entries = sorted(
        demos,
        key=lambda row: (
            str(row["suite"]), str(row["relative_path"]), str(row["demo_name"])
        ),
    )
    payload: dict[str, object] = {
        "schema": "sparseroute-wam.libero-manifest.v3",
        "dataset_root": str(root),
        "seed": args.seed,
        "suites": list(args.suites),
        "split_policy": {
            "unit": "whole_demo",
            "train_per_task": args.train_per_task,
            "val_per_task": args.val_per_task,
            "test_per_task": int(files[0]["demo_count"]) - args.train_per_task - args.val_per_task,
            "ranking": "sha256(seed|suite|relative_path|demo_name)",
        },
        "split_counts": dict(sorted(split_counts.items())),
        "files": files,
        "demos": canonical_entries,
        "action_stats": {
            "train": {
                "rows": action_rows,
                "continuous_dims": [0, 1, 2, 3, 4, 5],
                "continuous_mean": mean.tolist(),
                "continuous_std": std.tolist(),
                "continuous_min": action_min.tolist(),
                "continuous_max": action_max.tolist(),
                "gripper_dim": 6,
                "gripper_transform": "identity",
                "gripper_convention": "minus_one_open_plus_one_closed",
                "gripper_values": dict(sorted(gripper_counts.items())),
            }
        },
        "phase_contract": {
            "version": 2,
            "gripper_convention": "minus_one_open_plus_one_closed",
            "fit_split": "train_only",
            "names": phase_names,
            "priority_high_to_low": [
                "terminal_settle", "gripper_close", "gripper_open",
                "closed_transport", "mixed_motion", "rotation_dominant",
                "free_translation", "idle_or_precision",
            ],
            "thresholds": {
                "translation_active_q25": translation_active,
                "translation_high_q75": translation_high,
                "rotation_high_q75": rotation_high,
            },
            "train_row_counts": {
                name: int(phase_counts.get(name, 0)) for name in phase_names
            },
        },
        "language_contract": {
            "version": 1,
            "fit_split": "train_demo_tasks_only",
            "tokenization": "lowercase_ascii_alnum_words",
            "pooling": "masked_mean",
            "max_tokens": 16,
            "vocabulary": {
                token: index
                for index, token in enumerate(
                    ["<pad>", "<unk>"]
                    + sorted(
                        {
                            token
                            for instruction in train_task_instructions
                            for token in re.findall(r"[a-z0-9]+", instruction.lower())
                        }
                    )
                )
            },
            "train_instructions": sorted(train_task_instructions),
        },
    }
    digest_payload = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["content_sha256"] = hashlib.sha256(digest_payload).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "content_sha256": payload["content_sha256"],
                "split_counts": payload["split_counts"],
                "action_rows": action_rows,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
