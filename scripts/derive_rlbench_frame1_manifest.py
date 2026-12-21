#!/usr/bin/env python3
"""Derive a train-only RLBench manifest with action targets at deployment cadence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.source.read_text())
    if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unsupported source manifest")
    if int(payload["temporal_contract"]["frame_interval"]) != 2:
        raise ValueError("source manifest must have the audited two-frame interval")
    split = payload["offline_split_contract"]
    if split["train_episode_indices"] != [0, 63] or split["validation_episode_indices"] != [64, 71]:
        raise ValueError("unexpected train/selection protocol")
    if any(item["split"] not in {"train", "val"} for item in payload["episodes"]):
        raise ValueError("manifest contains data outside train and offline selection")
    payload["temporal_contract"]["frame_interval"] = 1
    payload["temporal_ablation"] = {
        "source_manifest": str(args.source.resolve()),
        "source_frame_interval": 2,
        "derived_frame_interval": 1,
        "reason": "actions[t] exactly equals ee_xyz[t+1]-ee_xyz[t]; serve one action per simulator step",
        "optimization_and_selection_splits_unchanged": True,
        "gate_or_test_data_used": False,
    }
    if args.output.exists():
        existing = json.loads(args.output.read_text())
        if existing != payload:
            raise FileExistsError(f"refusing to overwrite different manifest: {args.output}")
        return
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
