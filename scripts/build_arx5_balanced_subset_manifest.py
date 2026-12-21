#!/usr/bin/env python3
"""Build a deterministic task/robot-balanced ARX5 fast-lane manifest."""

from __future__ import annotations

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path


ARX5_MANIFEST_SCHEMA = "sparseroute-wam.robochallenge-arx5-manifest.v1"


def evenly_spaced(rows: list[dict], count: int) -> list[dict]:
    if count >= len(rows):
        return list(rows)
    if count <= 0:
        return []
    if count == 1:
        return [rows[len(rows) // 2]]
    indices = [round(index * (len(rows) - 1) / (count - 1)) for index in range(count)]
    return [rows[index] for index in indices]


def balanced_take(rows: list[dict], count: int) -> list[dict]:
    by_robot: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["episode_name"]):
        by_robot[row["robot_id"]].append(row)
    robot_ids = sorted(by_robot)
    allocations = {robot_id: count // len(robot_ids) for robot_id in robot_ids}
    for robot_id in robot_ids[: count % len(robot_ids)]:
        allocations[robot_id] += 1
    selected = []
    for robot_id in robot_ids:
        selected.extend(evenly_spaced(by_robot[robot_id], allocations[robot_id]))
    selected_names = {row["episode_name"] for row in selected}
    return [row for row in rows if row["episode_name"] in selected_names]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-task", default="turn_on_the_light_switch")
    parser.add_argument("--train-per-task", type=int, default=48)
    parser.add_argument("--val-per-task", type=int, default=12)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    if payload.get("schema") != ARX5_MANIFEST_SCHEMA:
        raise ValueError(
            f"unsupported source manifest schema: {payload.get('schema')!r}"
        )
    output = copy.deepcopy(payload)
    selected = []
    counts = {}
    for task in payload["tasks"]:
        counts[task] = {"train": 0, "val": 0, "test": 0}
        for split in ("train", "val"):
            rows = [
                row for row in payload["episodes"]
                if row["task"] == task and row["split"] == split
            ]
            if task == args.full_task:
                chosen = rows
            else:
                limit = args.train_per_task if split == "train" else args.val_per_task
                chosen = balanced_take(rows, limit)
            selected.extend(chosen)
            counts[task][split] = len(chosen)
    # A subset changes membership, not the ARX5 manifest wire format.  Keep the
    # canonical schema so every normal dataset consumer can load the result;
    # subset provenance belongs in subset_contract below.
    output["schema"] = ARX5_MANIFEST_SCHEMA
    output["episodes"] = selected
    output["counts"] = counts
    output["subset_contract"] = {
        "method": "per-task/per-robot episode-id-even",
        "full_task": args.full_task,
        "train_per_other_task": args.train_per_task,
        "val_per_other_task": args.val_per_task,
        "source_manifest": str(args.input.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "counts": counts}, indent=2))


if __name__ == "__main__":
    main()
