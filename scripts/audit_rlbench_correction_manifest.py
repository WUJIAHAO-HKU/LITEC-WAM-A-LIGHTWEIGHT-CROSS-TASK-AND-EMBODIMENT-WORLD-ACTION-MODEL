#!/usr/bin/env python3
"""Audit a train-only RLBench correction manifest and every referenced payload."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REQUIRED_KEYS = {
    "context_front",
    "context_wrist",
    "robot_state",
    "target_latent",
    "source_frame",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--min-samples", type=int, default=1)
    return parser.parse_args()


def audit(manifest_path: Path, expected_episodes: int, min_samples: int) -> dict:
    manifest_path = manifest_path.resolve()
    artifact = json.loads(manifest_path.read_text())
    required_metadata = {
        "schema": "sparseroute-wam.rlbench-train-corrections.v1",
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
    }
    for key, expected in required_metadata.items():
        if artifact.get(key) != expected:
            raise ValueError(f"manifest violates {key}={expected!r}")

    records = artifact.get("episodes", [])
    indices = [int(record["episode_index"]) for record in records]
    if sorted(indices) != list(range(expected_episodes)) or len(set(indices)) != len(indices):
        raise ValueError(f"episode coverage must be exactly 0..{expected_episodes - 1}")

    audited_samples = 0
    payload_bytes = 0
    for record in records:
        payload = (manifest_path.parent / record["payload"]).resolve()
        if not payload.is_file():
            raise FileNotFoundError(payload)
        if sha256(payload) != record["payload_sha256"]:
            raise ValueError(f"payload SHA256 mismatch: {payload}")
        payload_bytes += payload.stat().st_size
        with np.load(payload, allow_pickle=False) as arrays:
            missing = REQUIRED_KEYS - set(arrays.files)
            if missing:
                raise ValueError(f"payload missing keys {sorted(missing)}: {payload}")
            count = int(arrays["target_latent"].shape[0])
            if count != int(record["sample_count"]):
                raise ValueError(f"sample count mismatch: {payload}")
            if arrays["target_latent"].ndim != 2 or arrays["target_latent"].shape[1] != 7:
                raise ValueError(f"target_latent must be [N,7]: {payload}")
            for key in REQUIRED_KEYS:
                value = arrays[key]
                if value.shape[0] != count:
                    raise ValueError(f"leading dimension mismatch for {key}: {payload}")
                if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                    raise ValueError(f"non-finite values in {key}: {payload}")
        audited_samples += count

    declared_samples = int(artifact.get("sample_count", -1))
    if audited_samples != declared_samples or audited_samples < min_samples:
        raise ValueError(
            f"sample total mismatch/minimum failure: audited={audited_samples}, "
            f"declared={declared_samples}, minimum={min_samples}"
        )
    return {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "episodes": len(records),
        "samples": audited_samples,
        "payload_bytes": payload_bytes,
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "all_payload_sha256_verified": True,
        "all_numeric_values_finite": True,
    }


def main() -> None:
    args = parse_args()
    print(json.dumps(audit(args.manifest, args.expected_episodes, args.min_samples), indent=2))


if __name__ == "__main__":
    main()
