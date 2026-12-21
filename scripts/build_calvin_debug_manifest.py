#!/usr/bin/env python3
"""Build a train-only-fitted manifest for the official CALVIN debug split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from sparseroute_wam.data.libero_hdf5 import PhaseLabeler


PHASE_NAMES = [
    "idle_or_precision", "free_translation", "rotation_dominant",
    "gripper_close", "closed_transport", "gripper_open",
    "terminal_settle", "mixed_motion",
]


def annotations(root: Path, directory: str) -> list[dict]:
    payload = np.load(
        root / directory / "lang_annotations" / "auto_lang_ann.npy",
        allow_pickle=True,
    ).item()
    rows = []
    for instruction, task, indices in zip(
        payload["language"]["ann"], payload["language"]["task"],
        payload["info"]["indx"],
    ):
        rows.append(
            {
                "directory": directory,
                "instruction": str(instruction),
                "task": str(task),
                "start": int(indices[0]),
                "end": int(indices[1]),
            }
        )
    return rows


def frame(root: Path, directory: str, index: int) -> np.lib.npyio.NpzFile:
    return np.load(root / directory / f"episode_{index:07d}.npz")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    train = annotations(root, "training")
    validation = annotations(root, "validation")
    split_point = len(validation) // 2
    segments = [dict(row, split="train") for row in train]
    segments += [dict(row, split="val") for row in validation[:split_point]]
    segments += [dict(row, split="test") for row in validation[split_point:]]

    actions = []
    previous = []
    terminal = []
    for row in train:
        for index in range(row["start"], row["end"] + 1):
            with frame(root, "training", index) as value:
                actions.append(np.asarray(value["rel_actions"], dtype=np.float32))
            with frame(root, "training", max(index - 1, row["start"])) as value:
                previous.append(float(value["rel_actions"][-1]))
            terminal.append(float(index == row["end"]))
    action_array = np.stack(actions)
    continuous = action_array[:, :6]
    translation = np.linalg.norm(action_array[:, :3], axis=-1)
    rotation = np.linalg.norm(action_array[:, 3:6], axis=-1)
    thresholds = {
        "translation_active_q25": float(np.quantile(translation, 0.25)),
        "translation_high_q75": float(np.quantile(translation, 0.75)),
        "rotation_high_q75": float(np.quantile(rotation, 0.75)),
    }
    labeler = PhaseLabeler(
        thresholds["translation_active_q25"], thresholds["translation_high_q75"],
        thresholds["rotation_high_q75"],
    )
    labels = labeler.label(
        action_array, np.asarray(previous, dtype=np.float32),
        np.asarray(terminal), np.asarray(terminal),
    )
    counts = Counter(int(value) for value in labels.tolist())
    words = sorted(
        {
            word
            for row in train
            for word in re.findall(r"[a-z0-9]+", row["instruction"].lower())
        }
    )
    vocabulary = {"<pad>": 0, "<unk>": 1}
    vocabulary.update({word: index + 2 for index, word in enumerate(words)})
    payload = {
        "schema": "sparseroute-wam.calvin-manifest.v1",
        "dataset_root": str(root),
        "segments": segments,
        "split_counts": dict(Counter(row["split"] for row in segments)),
        "action_stats": {
            "train": {
                "continuous_mean": continuous.mean(0).tolist(),
                "continuous_std": continuous.std(0).clip(1e-6).tolist(),
                "continuous_min": continuous.min(0).tolist(),
                "continuous_max": continuous.max(0).tolist(),
            }
        },
        "phase_contract": {
            "names": PHASE_NAMES,
            "thresholds": thresholds,
            "train_row_counts": {
                name: int(counts.get(index, 0)) for index, name in enumerate(PHASE_NAMES)
            },
        },
        "language_contract": {
            "version": 1, "fit_split": "train", "max_tokens": 16,
            "pooling": "masked_mean", "tokenization": "lower_alnum_words",
            "vocabulary": vocabulary,
            "train_instructions": [row["instruction"] for row in train],
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["content_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "splits": payload["split_counts"], "vocab": len(vocabulary)}))


if __name__ == "__main__":
    main()
