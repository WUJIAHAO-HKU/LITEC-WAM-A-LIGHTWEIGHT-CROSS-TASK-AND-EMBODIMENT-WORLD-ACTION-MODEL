#!/usr/bin/env python3
"""Verify that a task-row update did not alter shared or other-task weights."""

from __future__ import annotations

import argparse
import json

import torch


ROW_KEYS = {"task_embedding.weight", "task_queries", "task_up", "task_bias"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    before = torch.load(args.before, map_location="cpu")
    after = torch.load(args.after, map_location="cpu")
    if before["tasks"] != after["tasks"]:
        raise ValueError("task vocabulary changed")
    task_index = before["tasks"].index(args.task)
    if set(before["route"]) != set(after["route"]):
        raise ValueError("route architecture changed")
    changed = {}
    shared_changed = []
    other_rows_changed = []
    for key, left in before["route"].items():
        right = after["route"][key]
        if key in ROW_KEYS:
            for index in range(len(before["tasks"])):
                if not torch.equal(left[index], right[index]):
                    if index != task_index:
                        other_rows_changed.append((key, before["tasks"][index]))
                    else:
                        changed[key] = float((left[index] - right[index]).abs().max())
        elif not torch.equal(left, right):
            shared_changed.append(key)
    result = {
        "task": args.task,
        "shared_parameters_unchanged": not shared_changed,
        "other_task_rows_unchanged": not other_rows_changed,
        "shared_changed": shared_changed,
        "other_rows_changed": other_rows_changed,
        "selected_task_row_max_abs_change": changed,
        "updated_task_rows_metadata": after.get("updated_task_rows"),
    }
    print(json.dumps(result, indent=2))
    if shared_changed or other_rows_changed or not changed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
