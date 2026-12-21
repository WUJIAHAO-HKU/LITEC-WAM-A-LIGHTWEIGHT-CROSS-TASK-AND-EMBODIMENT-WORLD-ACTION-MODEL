#!/usr/bin/env python3
"""Extend a split-safe PointRoute source with two ordinary RLBench tasks.

The original 0..63 demonstrations are training data; 64..71 are offline
selection only. No closed-loop gate or official validation episode is copied.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from precompute_phase125_point_cache import process_one


NEW_TASKS = ("close_fridge", "close_microwave")


def link_checked(source: Path, destination: Path) -> None:
    source = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.resolve(strict=True) != source:
            raise ValueError(f"existing link points elsewhere: {destination}")
    else:
        destination.symlink_to(source)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-source", type=Path, required=True)
    parser.add_argument("--prior-context-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, required=True)
    parser.add_argument("--close-fridge-rgbd-root", type=Path, required=True)
    parser.add_argument("--close-microwave-rgbd-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    old = json.loads(args.prior_source.read_text())
    if (old.get("schema") != "sparseroute-wam.rlbench-point-route-teacher-recovery-trainonly.v2"
            or old.get("official_validation_used") is not False
            or old.get("sealed_test_used") is not False):
        raise ValueError("prior source lacks split-safe provenance")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    out = args.output_root.resolve()
    if (out / "source.json").exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    point_root = out / "point_cache"
    context_root = out / "world_context"
    old_points = Path(old["point_cache_root"])
    mappings = []
    for original in old["mappings"]:
        row = dict(original)
        task = str(row["task"])
        variation = 0 if task == "pick_and_lift" else 1
        index = int(row["new_index"])
        row["variation"] = variation
        folder = Path(task) / f"variation{variation}"
        stem = f"episode{index}"
        for suffix in ("points", "states"):
            link_checked(old_points / folder / f"{stem}.{suffix}.npy",
                         point_root / folder / f"{stem}.{suffix}.npy")
        link_checked(args.prior_context_root / folder / f"{stem}.context.npy",
                     context_root / folder / f"{stem}.context.npy")
        mappings.append(row)
    jobs = []
    original_root = args.original_root.resolve()
    rgbd_roots = {
        "close_fridge": args.close_fridge_rgbd_root.resolve(),
        "close_microwave": args.close_microwave_rgbd_root.resolve(),
    }
    for task in NEW_TASKS:
        for index in range(72):
            episode = rgbd_roots[task] / task / "variation0" / f"episode{index}.npz"
            if not episode.is_file():
                raise FileNotFoundError(episode)
            jobs.append((str(episode), str(rgbd_roots[task]), str(point_root), 16))
            mappings.append({
                "task": task, "variation": 0, "new_index": index,
                "source_index": index,
                "source_split": "train" if index < 64 else "offline_val",
                "kind": "original", "source": str(episode),
            })
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process_one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            row = future.result()
            if count % 12 == 0 or count == len(jobs):
                print(json.dumps({"cached": count, "total": len(jobs),
                                  "last": row["source"]}), flush=True)
    source = dict(old)
    source.update({
        "data_root": str(original_root),
        "point_cache_root": str(point_root),
        "world_context_root": str(context_root),
        "mappings": mappings,
        "teacher_train_count": {**old["teacher_train_count"],
                                **{task: 0 for task in NEW_TASKS}},
        "recovery_train_count": {**old["recovery_train_count"],
                                 **{task: 0 for task in NEW_TASKS}},
        "unified_tasks": ["pick_and_lift", "slide_cabinet_open", *NEW_TASKS],
        "source_explanation": "Prior train-only point episodes plus original 0..63 training and 64..71 offline-selection demonstrations for each added task",
    })
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n")
    print(json.dumps({"complete": True, "episodes": len(mappings),
                      "tasks": source["unified_tasks"],
                      "official_validation_used": False,
                      "sealed_test_used": False}), flush=True)


if __name__ == "__main__":
    main()
