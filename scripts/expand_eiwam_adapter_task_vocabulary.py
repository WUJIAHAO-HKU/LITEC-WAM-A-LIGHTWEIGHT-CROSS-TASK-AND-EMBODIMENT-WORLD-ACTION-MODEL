#!/usr/bin/env python3
"""Expand an EI-WAM adapter to an appended ARX5 task vocabulary without training."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import torch


EMBEDDING_KEY = "arx5_task_embedding.weight"


def load_torch(path: Path) -> dict:
    return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = load_torch(args.input)
    manifest = json.loads(args.target_manifest.read_text(encoding="utf-8"))
    target_tasks = list(manifest["tasks"])
    source_tasks = list(source["tasks"])
    if target_tasks[: len(source_tasks)] != source_tasks:
        raise ValueError(
            "target task vocabulary must be an exact append-only extension: "
            f"{source_tasks} -> {target_tasks}"
        )
    if len(target_tasks) < len(source_tasks):
        raise ValueError("target task vocabulary is smaller than the source")

    payload = copy.deepcopy(source)
    adapter = payload["adapter"]
    old_weight = adapter[EMBEDDING_KEY]
    if old_weight.ndim != 2 or old_weight.shape[0] != len(source_tasks):
        raise ValueError(
            f"invalid task embedding shape {tuple(old_weight.shape)} for "
            f"{len(source_tasks)} source tasks"
        )
    added = len(target_tasks) - len(source_tasks)
    if added:
        mean_row = old_weight.mean(dim=0, keepdim=True)
        new_weight = torch.cat((old_weight, mean_row.repeat(added, 1)), dim=0)
        adapter[EMBEDDING_KEY] = new_weight
    else:
        new_weight = old_weight

    payload["tasks"] = target_tasks
    payload["manifest"] = str(args.target_manifest.resolve())
    payload["ei_config"]["arx5_tasks"] = len(target_tasks)
    delta = int(added * old_weight.shape[1])
    counts = payload.get("parameter_counts", {})
    if "total" in counts:
        counts["total"] = int(counts["total"]) + delta
    if "trainable_arx5" in counts:
        counts["trainable_arx5"] = int(counts["trainable_arx5"]) + delta
    payload["task_vocabulary_expansion"] = {
        "method": "append_mean_of_existing_task_embeddings",
        "source_checkpoint": str(args.input.resolve()),
        "source_tasks": source_tasks,
        "target_tasks": target_tasks,
        "added_rows": added,
        "existing_rows_preserved_exactly": True,
    }

    if not torch.equal(adapter[EMBEDDING_KEY][: len(source_tasks)], old_weight):
        raise AssertionError("existing task embeddings changed during expansion")
    if added and not torch.equal(
        adapter[EMBEDDING_KEY][len(source_tasks) :],
        old_weight.mean(dim=0, keepdim=True).repeat(added, 1),
    ):
        raise AssertionError("new task embeddings do not match the declared initializer")
    for key, value in source["adapter"].items():
        if key != EMBEDDING_KEY and not torch.equal(payload["adapter"][key], value):
            raise AssertionError(f"adapter tensor changed unexpectedly: {key}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, args.output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "source_tasks": len(source_tasks),
                "target_tasks": len(target_tasks),
                "added_parameters": delta,
                "existing_adapter_tensors_preserved": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
