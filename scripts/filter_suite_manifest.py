#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument(
        "--task-substring",
        default="",
        help="Optional task filename substring; when set, train/val are task-specific.",
    )
    parser.add_argument("--phase-plan-map", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    task_substring = args.task_substring.strip().lower()
    selected = []
    for row in payload["demos"]:
        split = row.get("split")
        same_suite = row.get("suite") == args.suite
        same_task = not task_substring or task_substring in str(
            row.get("relative_path", "")
        ).lower()
        if split == "train" and same_suite and same_task:
            selected.append(row)
        elif split == "val" and (not task_substring or (same_suite and same_task)):
            selected.append(row)
    train = [row for row in selected if row["split"] == "train"]
    if not train:
        raise ValueError("suite selected no training demonstrations")
    payload["demos"] = selected
    payload.pop("content_sha256", None)
    payload["suite_filter"] = args.suite
    if task_substring:
        payload["task_substring_filter"] = task_substring
    if args.phase_plan_map is not None:
        raw_plans = json.loads(args.phase_plan_map.read_text(encoding="utf-8"))
        payload["phase_language_plans"] = {
            str(task): [str(row["instruction"]) for row in rows]
            for task, rows in raw_plans.items()
        }
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(digest).hexdigest()
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "suite": args.suite,
        "task_substring": task_substring,
        "train": len(train),
        "val": len(selected) - len(train),
    }))


if __name__ == "__main__":
    main()
