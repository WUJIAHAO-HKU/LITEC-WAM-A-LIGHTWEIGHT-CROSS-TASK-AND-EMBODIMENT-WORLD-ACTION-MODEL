#!/usr/bin/env python3
"""Give new train-only recovery episodes unique IDs before manifest/cache merge.

This only changes episode names and the two ID fields in their metadata. The
trajectory arrays, images, split, source seed, and expert-success evidence stay
unchanged. Run only after the corresponding collector has exited.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=2000)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root.name not in {
        "phase1658_pick_onpolicy_context_trainonly",
        "phase1659_slide_onpolicy_context_trainonly",
    }:
        raise ValueError(f"unexpected recovery root: {root}")
    if args.offset < 1000:
        raise ValueError("offset must put episodes into a fresh ID range")

    plans = []
    for path in sorted(root.iterdir()):
        metadata_path = path / "metadata.json"
        if not path.is_dir() or not metadata_path.is_file():
            continue
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("schema") != "sparseroute-wam.rlbench-onpolicy-contextual-recovery-demo.v1":
            raise ValueError(f"unexpected recovery schema: {metadata_path}")
        if metadata.get("split") != "train" or metadata.get("expert_final_success") is not True:
            raise ValueError(f"unvalidated recovery episode: {metadata_path}")
        old_id = int(metadata["episode_index"])
        if old_id >= 5000:
            continue
        if not 3000 <= old_id < 4000 or metadata.get("native_episode") != f"episode{old_id}":
            raise ValueError(f"unexpected old ID: {metadata_path}")
        if not path.name.endswith(f"__episode{old_id}"):
            raise ValueError(f"path and metadata disagree: {path}")
        new_id = old_id + args.offset
        destination = path.with_name(path.name[: -len(str(old_id))] + str(new_id))
        if destination.exists():
            raise FileExistsError(destination)
        plans.append((path, destination, metadata, old_id, new_id))

    print(json.dumps({"root": str(root), "planned": len(plans),
                      "ids": [[old, new] for _, _, _, old, new in plans],
                      "applied": bool(args.apply)}))
    if not args.apply:
        return
    for source, destination, metadata, old_id, new_id in plans:
        source.rename(destination)
        metadata["collected_episode_index"] = old_id
        metadata["episode_index"] = new_id
        metadata["native_episode"] = f"episode{new_id}"
        temporary = destination / "metadata.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2))
        os.replace(temporary, destination / "metadata.json")


if __name__ == "__main__":
    main()
