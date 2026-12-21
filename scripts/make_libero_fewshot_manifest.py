#!/usr/bin/env python3
"""Create a deterministic per-task few-shot view of a frozen LIBERO manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-demos-per-task", type=int, default=5)
    parser.add_argument("--selection-seed", type=int, default=20260916)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict]] = defaultdict(list)
    validation: list[dict] = []
    for row in payload["demos"]:
        if row["split"] == "train":
            grouped[row["relative_path"]].append(row)
        else:
            validation.append(row)
    selected: list[dict] = []
    for relative, rows in sorted(grouped.items()):
        ordered = sorted(
            rows,
            key=lambda row: hashlib.sha256(
                f"{args.selection_seed}:{relative}:{row['demo_name']}".encode()
            ).hexdigest(),
        )
        if len(ordered) < args.train_demos_per_task:
            raise ValueError(f"not enough demonstrations for {relative}")
        selected.extend(ordered[: args.train_demos_per_task])
    output = dict(payload)
    output["demos"] = selected + validation
    output["fewshot_contract"] = {
        "train_demos_per_task": args.train_demos_per_task,
        "selection_seed": args.selection_seed,
        "tasks": len(grouped),
        "train_demos": len(selected),
        "validation_demos": len(validation),
        "preprocessing_statistics": "frozen from full training manifest for paired comparability",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["fewshot_contract"], indent=2))


if __name__ == "__main__":
    main()
