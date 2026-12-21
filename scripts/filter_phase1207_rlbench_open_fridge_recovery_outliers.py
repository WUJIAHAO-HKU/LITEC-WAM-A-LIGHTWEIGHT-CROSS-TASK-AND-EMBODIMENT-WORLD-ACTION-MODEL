#!/usr/bin/env python3
"""Remove physically unreachable temporal labels from train-only recovery data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = ROOT / "results/phase1206_rlbench_open_fridge_temporal_recovery_data"
OUT = ROOT / "results/phase1207_rlbench_open_fridge_temporal_recovery_filtered"
MAX_TRANSLATION_M = 0.04
MAX_ROTATION_RAD = 0.15


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifests = sorted(SOURCE.glob("*/manifest.json"))
    if len(manifests) != 9:
        raise RuntimeError(f"expected nine source manifests, got {len(manifests)}")
    removed_total = 0
    retained_total = 0
    for source_manifest in manifests:
        source = json.loads(source_manifest.read_text())
        destination = OUT / source_manifest.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        records = []
        removed_records = []
        for record in source["episodes"]:
            source_path = source_manifest.parent / record["payload"]
            with np.load(source_path, allow_pickle=False) as loaded:
                payload = {key: np.asarray(loaded[key]) for key in loaded.files}
            count = len(payload["recovery_required"])
            positive = payload["recovery_required"] >= 0.5
            sequence = payload["target_recovery_sequence"]
            trans = np.max(np.abs(sequence[:, :, :3]), axis=(1, 2))
            rotation = np.max(np.abs(sequence[:, :, 3:6]), axis=(1, 2))
            outlier_positive = positive & (
                (trans > MAX_TRANSLATION_M) | (rotation > MAX_ROTATION_RAD)
            )
            bad_frames = np.unique(payload["source_frame"][outlier_positive])
            keep = ~np.isin(payload["source_frame"], bad_frames)
            removed = int(count - np.count_nonzero(keep))
            output_payload = {
                key: value[keep] if value.ndim >= 1 and len(value) == count else value
                for key, value in payload.items()
            }
            output_path = destination / record["payload"]
            np.savez_compressed(output_path, **output_payload)
            records.append({
                **record,
                "sample_count": int(np.count_nonzero(keep)),
                "payload": output_path.name,
                "payload_sha256": sha256(output_path),
            })
            if removed:
                removed_records.append({
                    "episode_index": int(record["episode_index"]),
                    "removed_samples": removed,
                    "removed_source_frames": bad_frames.astype(int).tolist(),
                })
            removed_total += removed
            retained_total += int(np.count_nonzero(keep))
        artifact = {
            **source,
            "episodes": records,
            "sample_count": sum(row["sample_count"] for row in records),
            "physical_target_filter": {
                "maximum_translation_m": MAX_TRANSLATION_M,
                "maximum_rotation_rad": MAX_ROTATION_RAD,
                "paired_source_frames_removed": True,
                "removed_records": removed_records,
                "uses_only_train_demonstrations": True,
            },
        }
        (destination / "manifest.json").write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({
        "manifests": len(manifests),
        "removed_samples": removed_total,
        "retained_samples": retained_total,
        "maximum_translation_m": MAX_TRANSLATION_M,
        "maximum_rotation_rad": MAX_ROTATION_RAD,
    }, indent=2))


if __name__ == "__main__":
    main()
