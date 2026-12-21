#!/usr/bin/env python3
"""Pack raw policy-state DAgger labels into an action-only LIBERO manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


def _images(directory: Path) -> np.ndarray:
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise ValueError(f"no images in {directory}")
    return np.stack(
        [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in paths]
    )


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _relative_to_blockdata(path: Path) -> str:
    return path.resolve().relative_to(Path("/root/blockdata")).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument(
        "--sample-filter",
        choices=["all", "contact"],
        default="all",
        help="Select all DAgger states or only contact-band supervision anchors.",
    )
    args = parser.parse_args()

    episodes = sorted(args.raw_root.glob("*/episodes/*"))
    if not episodes:
        episodes = sorted((args.raw_root / "episodes").glob("*"))
    if not episodes:
        raise ValueError("no raw DAgger episodes found")
    args.output_root.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, int, str], list[Path]] = defaultdict(list)
    for episode in episodes:
        meta = json.loads((episode / "recovery_metadata.json").read_text())
        grouped[(meta["suite"], int(meta["task_id"]), meta["task_name"])].append(episode)

    train_entries = []
    total_steps = 0
    for (suite, task_id, task_name), task_episodes in sorted(grouped.items()):
        suite_dir = args.output_root / suite
        suite_dir.mkdir(parents=True, exist_ok=True)
        path = suite_dir / f"{task_name}_demo.hdf5"
        temporary = path.with_suffix(".hdf5.tmp")
        with h5py.File(temporary, "w") as handle:
            data = handle.create_group("data")
            for demo_index, episode in enumerate(task_episodes):
                teacher_actions = np.load(episode / "actions.npy").astype(np.float32)
                qpos = np.load(episode / "qpos.npy").astype(np.float32)
                labels = _jsonl(episode / "progress_labels.jsonl")
                training_mask = np.asarray(
                    [
                        True
                        if args.sample_filter == "all"
                        else bool(label.get("contact_band", False))
                        for label in labels
                    ],
                    dtype=np.uint8,
                )
                policy_actions = np.asarray(
                    [label["policy_action"] for label in labels], dtype=np.float32
                )
                head = _images(episode / "head_images")
                wrist = _images(episode / "left_wrist_images")
                count = len(teacher_actions)
                if not (
                    count == len(qpos) == len(labels) == len(head) == len(wrist)
                    and teacher_actions.shape[1:] == (7,)
                    and qpos.shape[1:] == (9,)
                ):
                    raise ValueError(f"inconsistent episode {episode}")
                pad = 8
                teacher_padded = np.concatenate(
                    [teacher_actions, np.repeat(teacher_actions[-1:], pad, axis=0)]
                )
                policy_padded = np.concatenate(
                    [policy_actions, np.repeat(policy_actions[-1:], pad, axis=0)]
                )
                qpos_padded = np.concatenate(
                    [qpos, np.repeat(qpos[-1:], pad, axis=0)]
                )
                head_padded = np.concatenate(
                    [head, np.repeat(head[-1:], pad, axis=0)]
                )
                wrist_padded = np.concatenate(
                    [wrist, np.repeat(wrist[-1:], pad, axis=0)]
                )
                demo = data.create_group(f"demo_{demo_index}")
                demo.attrs["recovery_supervision"] = True
                demo.attrs["valid_steps"] = count
                demo.attrs["source_episode"] = str(episode)
                demo.create_dataset("actions", data=teacher_padded)
                demo.create_dataset("policy_actions", data=policy_padded)
                demo.create_dataset(
                    "training_mask",
                    data=np.concatenate([training_mask, np.zeros(pad, np.uint8)]),
                )
                demo.create_dataset("robot_states", data=qpos_padded)
                demo.create_dataset("rewards", data=np.zeros(count + pad, np.float32))
                demo.create_dataset("dones", data=np.zeros(count + pad, np.uint8))
                obs = demo.create_group("obs")
                obs.create_dataset("agentview_rgb", data=head_padded, compression="lzf")
                obs.create_dataset("eye_in_hand_rgb", data=wrist_padded, compression="lzf")
                total_steps += count
                train_entries.append({
                    "demo_name": f"demo_{demo_index}",
                    "num_samples": count + pad,
                    "relative_path": _relative_to_blockdata(path),
                    "split": "train",
                    "suite": suite,
                    "recovery_supervision": True,
                    "task_id": task_id,
                })
        os.replace(temporary, path)

    base = json.loads(args.base_manifest.read_text())
    base_root = Path(base["dataset_root"])
    val_entries = []
    for entry in base["demos"]:
        if entry["split"] != "val":
            continue
        copied = dict(entry)
        copied["relative_path"] = _relative_to_blockdata(
            base_root / entry["relative_path"]
        )
        val_entries.append(copied)
    payload = {
        key: value
        for key, value in base.items()
        if key not in {"content_sha256", "dataset_root", "demos"}
    }
    payload["dataset_root"] = "/root/blockdata"
    payload["demos"] = train_entries + val_entries
    payload["recovery_contract"] = {
        "policy_state_dagger": True,
        "action_only": True,
        "teacher_horizon": "repeat_current_label_for_commit1_policy",
        "episodes": len(episodes),
        "steps": total_steps,
        "sample_filter": args.sample_filter,
        "eligible_steps": int(
            sum(
                sum(
                    bool(json.loads(line).get("contact_band", False))
                    if args.sample_filter == "contact"
                    else 1
                    for line in (episode / "progress_labels.jsonl").read_text().splitlines()
                    if line.strip()
                )
                for episode in episodes
            )
        ),
        "evaluation_state_excluded": 0,
    }
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(digest).hexdigest()
    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "episodes": len(episodes),
        "steps": total_steps,
        "train_entries": len(train_entries),
        "val_entries": len(val_entries),
        "manifest": str(args.output_manifest),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
