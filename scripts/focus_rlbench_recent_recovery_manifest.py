#!/usr/bin/env python3
"""Train-only focused manifest for a post-failure recovery curriculum."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recent-root", type=Path, action="append", required=True)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--original-train-max-index", type=int, default=15)
    args = parser.parse_args()
    if not 0 <= args.original_train_max_index <= 63:
        raise ValueError("original training index must stay in the optimization split")
    payload = json.loads(args.input.read_text())
    if payload.get("schema") != "sparseroute-wam.rlbench-eiwam-manifest.v1":
        raise ValueError("unexpected manifest schema")
    tasks = set(args.task)
    if not tasks or tasks - set(payload["tasks"]):
        raise ValueError("unknown or empty task selection")
    roots = [root.resolve(strict=True) for root in args.recent_root]
    rows = []
    recent_counts = {task: 0 for task in tasks}
    for row in payload["episodes"]:
        if row["split"] != "train" or row["task"] not in tasks:
            rows.append(row)
            continue
        index = int(row["episode_index"])
        absolute = Path(row.get("absolute_path", Path(payload["converted_root"]) / row["relative_path"]))
        recent = absolute.parent.resolve() in roots
        if recent:
            if row.get("augmentation") != "real_simulator_scripted_expert_with_onpolicy_context":
                raise ValueError(f"unexpected recent recovery kind: {absolute}")
            if int(row.get("origin_train_episode_index", 64)) > 63:
                raise ValueError(f"recovery is not train-only: {absolute}")
            recent_counts[row["task"]] += 1
        if recent or index <= args.original_train_max_index:
            rows.append(row)
    if any(count < 1 for count in recent_counts.values()):
        raise ValueError(f"missing recent recoveries: {recent_counts}")
    focused = dict(payload)
    focused["episodes"] = rows
    focused["task_episode_counts"] = {
        task: sum(row["task"] == task for row in rows) for task in payload["tasks"]
    }
    focused["training_augmentation"] = {
        "kind": "recent_train_only_onpolicy_expert_recovery_curriculum",
        "recent_recovery_episodes_by_task": recent_counts,
        "original_train_max_index": args.original_train_max_index,
        "official_validation_used": False,
        "sealed_test_used": False,
        "inference_route_added": False,
        "normalization": "unchanged_frozen_train_statistics",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(focused, indent=2))
    print(json.dumps({"output": str(args.output), "episodes": len(rows),
                      "recent_counts": recent_counts,
                      "selected_task_counts": {task: focused["task_episode_counts"][task]
                                               for task in sorted(tasks)}}))


if __name__ == "__main__":
    main()
