#!/usr/bin/env python3
"""Filter paired train-only recovery labels that exceed controller bounds."""

from __future__ import annotations

import argparse
import hashlib
import json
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
    parser.add_argument("--source-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-translation-m", type=float, default=0.04)
    parser.add_argument("--max-rotation-rad", type=float, default=0.15)
    args = parser.parse_args()

    removed_total = 0
    retained_total = 0
    outputs = []
    for source_manifest in args.source_manifests:
        source = json.loads(source_manifest.read_text())
        if (
            source.get("source_split") != "train"
            or source.get("validation_data_used") is not False
            or source.get("test_data_used") is not False
        ):
            raise ValueError(f"unsafe recovery manifest: {source_manifest}")
        destination = args.output_root / source_manifest.parent.name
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
            translation = np.max(np.abs(sequence[:, :, :3]), axis=(1, 2))
            rotation = np.max(np.abs(sequence[:, :, 3:6]), axis=(1, 2))
            outlier = positive & (
                (translation > args.max_translation_m)
                | (rotation > args.max_rotation_rad)
            )
            bad_frames = np.unique(payload["source_frame"][outlier])
            keep = ~np.isin(payload["source_frame"], bad_frames)
            removed = int(count - np.count_nonzero(keep))
            output_payload = {
                key: value[keep] if value.ndim >= 1 and len(value) == count else value
                for key, value in payload.items()
            }
            output_path = destination / record["payload"]
            np.savez_compressed(output_path, **output_payload)
            records.append(
                {
                    **record,
                    "sample_count": int(np.count_nonzero(keep)),
                    "payload": output_path.name,
                    "payload_sha256": sha256(output_path),
                }
            )
            if removed:
                removed_records.append(
                    {
                        "episode_index": int(record["episode_index"]),
                        "removed_samples": removed,
                        "removed_source_frames": bad_frames.astype(int).tolist(),
                    }
                )
            removed_total += removed
            retained_total += int(np.count_nonzero(keep))
        artifact = {
            **source,
            "episodes": records,
            "sample_count": sum(row["sample_count"] for row in records),
            "physical_target_filter": {
                "maximum_translation_m": args.max_translation_m,
                "maximum_rotation_rad": args.max_rotation_rad,
                "paired_source_frames_removed": True,
                "removed_records": removed_records,
                "uses_only_train_demonstrations": True,
            },
        }
        output_manifest = destination / "manifest.json"
        output_manifest.write_text(json.dumps(artifact, indent=2) + "\n")
        outputs.append(str(output_manifest))
    print(
        json.dumps(
            {
                "output_manifests": outputs,
                "removed_samples": removed_total,
                "retained_samples": retained_total,
                "maximum_translation_m": args.max_translation_m,
                "maximum_rotation_rad": args.max_rotation_rad,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
