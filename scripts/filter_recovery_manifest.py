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
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--relative-path-contains")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    selected = [
        row for row in payload["demos"]
        if row["split"] == "val"
        or (
            row["split"] == "train"
            and row.get("suite") == args.suite
            and (
                int(row.get("task_id", -1)) == args.task_id
                or (
                    args.relative_path_contains is not None
                    and args.relative_path_contains in row.get("relative_path", "")
                )
            )
        )
    ]
    train = [row for row in selected if row["split"] == "train"]
    if not train:
        raise ValueError("filter selected no training demonstrations")
    payload["demos"] = selected
    payload.pop("content_sha256", None)
    payload["task_filter"] = {"suite": args.suite, "task_id": args.task_id}
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(digest).hexdigest()
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"train": len(train), "val": len(selected) - len(train)}))


if __name__ == "__main__":
    main()
