#!/usr/bin/env python3
"""Merge audited, disjoint train-only RLBench correction manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaded = [(path.resolve(), json.loads(path.read_text())) for path in args.manifests]
    first = loaded[0][1]
    required = {
        "schema": "sparseroute-wam.rlbench-train-corrections.v1",
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
    }
    for path, artifact in loaded:
        for key, expected in required.items():
            if artifact.get(key) != expected:
                raise ValueError(f"{path} violates {key}={expected!r}")
        for key in ("protocol", "task", "formal_manifest_sha256"):
            if artifact.get(key) != first.get(key):
                raise ValueError(f"correction shards disagree on {key}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    episodes = []
    seen = set()
    for manifest_path, artifact in loaded:
        for record in artifact["episodes"]:
            index = int(record["episode_index"])
            if index in seen:
                raise ValueError(f"duplicate correction episode: {index}")
            seen.add(index)
            payload_path = (manifest_path.parent / record["payload"]).resolve()
            if sha256(payload_path) != record["payload_sha256"]:
                raise ValueError(f"payload SHA256 mismatch: {payload_path}")
            merged = dict(record)
            merged["payload"] = os.path.relpath(payload_path, args.output.parent)
            episodes.append(merged)
    episodes.sort(key=lambda item: int(item["episode_index"]))
    expected = set(range(args.expected_episodes))
    if seen != expected:
        raise ValueError(
            f"merged episode coverage mismatch; missing={sorted(expected-seen)}, "
            f"unexpected={sorted(seen-expected)}"
        )
    output = {
        "schema": required["schema"],
        "protocol": first["protocol"],
        "task": first["task"],
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "formal_manifest": first["formal_manifest"],
        "formal_manifest_sha256": first["formal_manifest_sha256"],
        "collector_config": first["collector_config"],
        "sample_count": int(sum(item["sample_count"] for item in episodes)),
        "episodes": episodes,
        "source_manifests": [str(path) for path, _ in loaded],
    }
    args.output.write_text(json.dumps(output, indent=2))
    print(
        f"[correction-merge] wrote {args.output} episodes={len(episodes)} "
        f"samples={output['sample_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
