#!/usr/bin/env python3
"""Rebuild base-episode caches shadowed by a new recovery ID before reindexing."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, action="append", required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial16-cache-root", type=Path, required=True)
    parser.add_argument("--spatial32-cache-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    base = {(r["task"], int(r["episode_index"])): r
            for r in manifest["episodes"] if r["split"] == "train"}
    collisions = {}
    for root in args.recovery_root:
        for meta_path in root.glob("*/metadata.json"):
            meta = json.loads(meta_path.read_text())
            if meta.get("split") != "train" or meta.get("expert_final_success") is not True:
                raise ValueError(f"invalid recovery row: {meta_path}")
            old_id = int(meta.get("collected_episode_index", meta["episode_index"]))
            key = (meta["task"], old_id)
            if key in base:
                collisions[key] = base[key]
    print(json.dumps({"collisions": [[task, index] for task, index in collisions],
                      "applied": bool(args.apply)}))
    if not args.apply or not collisions:
        return

    work = args.work_root.resolve()
    if not work.name.startswith("phase1660_"):
        raise ValueError(f"unexpected work root: {work}")
    source_root = work / "base_sources"
    source_root.mkdir(parents=True, exist_ok=True)
    for (task, index), row in collisions.items():
        source = Path(row.get("absolute_path", Path(manifest["converted_root"]) / row["relative_path"]))
        if not (source / "metadata.json").is_file():
            raise FileNotFoundError(source)
        link = source_root / f"{task}__episode{index}"
        if not link.exists():
            link.symlink_to(source, target_is_directory=True)
        variation = int(row["variation"])
        for cache_root in (args.feature_cache_root, args.spatial16_cache_root,
                           args.spatial32_cache_root):
            cache = cache_root / task / f"variation_{variation}" / f"episode_{index:03d}.npy"
            if cache.exists():
                backup = cache.with_name(cache.name + ".phase1660_collision_backup")
                if backup.exists():
                    raise FileExistsError(backup)
                cache.rename(backup)

    repo = args.repo.resolve()
    commands = [
        ["scripts/cache_rlbench_spatial_grids.py", "--converted-root", str(source_root),
         "--output-root", str(args.spatial16_cache_root), "--grid-size", "16", "--image-size", "64"],
        ["scripts/cache_rlbench_spatial_grids.py", "--converted-root", str(source_root),
         "--output-root", str(args.spatial32_cache_root), "--grid-size", "32", "--image-size", "64"],
        ["scripts/cache_rlbench_eiwam_features.py", "--converted-root", str(source_root),
         "--base-checkpoint", str(args.base_checkpoint), "--output-root",
         str(args.feature_cache_root), "--image-size", "64", "--batch-frames", "256"],
    ]
    for command in commands:
        subprocess.run([sys.executable, *command], cwd=repo, check=True)


if __name__ == "__main__":
    main()
