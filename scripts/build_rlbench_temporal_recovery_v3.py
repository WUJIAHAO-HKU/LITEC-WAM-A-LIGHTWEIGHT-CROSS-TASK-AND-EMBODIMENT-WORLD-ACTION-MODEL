#!/usr/bin/env python3
"""Add train-only expert recovery chunks to v2 contact-recovery pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=3)
    args = parser.parse_args()
    if not 2 <= args.horizon <= 8:
        raise ValueError("temporal recovery horizon must be in [2, 8]")

    sys.path.insert(0, str(args.rlbench_root / "controlvla_eval"))
    import rlbench_action_adapter

    source = json.loads(args.source_manifest.read_text())
    if (
        source.get("schema") != "sparseroute-wam.rlbench-contact-recovery.v2"
        or source.get("source_split") != "train"
        or source.get("validation_data_used") is not False
        or source.get("test_data_used") is not False
    ):
        raise ValueError("source must be a protocol-safe train-only v2 manifest")
    task = str(source["task"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    positive_sequences = []
    for record in source["episodes"]:
        episode_index = int(record["episode_index"])
        if episode_index > 63 or record.get("split") != "train":
            raise ValueError("temporal recovery crossed the 0-63 train boundary")
        source_path = args.source_manifest.parent / record["payload"]
        trajectory_path = (
            args.trajectory_root / task / "variation0" / f"episode{episode_index}.npz"
        )
        with np.load(source_path, allow_pickle=False) as loaded:
            payload = {key: np.asarray(loaded[key]) for key in loaded.files}
        with np.load(trajectory_path, allow_pickle=False) as trajectory:
            ee_pose = np.asarray(trajectory["ee_pose"], dtype=np.float32)
            gripper = np.asarray(trajectory["gripper"], dtype=np.float32)
        count = len(payload["target_latent"])
        sequence = np.zeros((count, args.horizon, 7), dtype=np.float32)
        valid = np.asarray(payload["recovery_required"] >= 0.5, dtype=np.float32)
        for sample_index in range(count):
            if not valid[sample_index]:
                continue
            frame = int(payload["source_frame"][sample_index])
            sequence[sample_index, 0] = payload["target_latent"][sample_index]
            for offset in range(1, args.horizon):
                left = min(frame + offset - 1, len(ee_pose) - 1)
                right = min(frame + offset, len(ee_pose) - 1)
                absolute = np.concatenate(
                    (ee_pose[right], [float(gripper[right] >= 0.5)])
                ).astype(np.float32)
                sequence[sample_index, offset] = (
                    rlbench_action_adapter.absolute_action_to_latent(
                        absolute, ee_pose[left]
                    )
                )
            positive_sequences.append(sequence[sample_index])
        payload["target_recovery_sequence"] = sequence
        payload["recovery_sequence_valid"] = valid
        output_path = args.output_dir / record["payload"]
        np.savez_compressed(output_path, **payload)
        records.append(
            {
                **record,
                "payload": output_path.name,
                "payload_sha256": sha256(output_path),
            }
        )

    positives = np.asarray(positive_sequences, dtype=np.float32)
    artifact = {
        **source,
        "schema": "sparseroute-wam.rlbench-contact-recovery.v3",
        "source_manifest": str(args.source_manifest.resolve()),
        "source_manifest_sha256": sha256(args.source_manifest),
        "episodes": records,
        "temporal_recovery": {
            "horizon": args.horizon,
            "action_contract": "world_delta_xyz+relative_axis_angle+discrete_gripper",
            "first_action": "perturbed_state_to_same-frame expert route",
            "later_actions": "expert frame-to-frame continuation",
            "positive_sequences": int(len(positives)),
            "translation_abs_max_m": float(np.abs(positives[..., :3]).max()),
            "rotation_abs_max_rad": float(np.abs(positives[..., 3:6]).max()),
            "uses_only_train_demonstrations": True,
        },
        "validation_data_used": False,
        "test_data_used": False,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps(artifact["temporal_recovery"], indent=2))


if __name__ == "__main__":
    main()
