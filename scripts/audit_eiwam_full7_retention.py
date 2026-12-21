#!/usr/bin/env python3
"""Audit tensor preservation and shared-backbone isolation for the final seven routes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--raw-map", type=Path, required=True)
    parser.add_argument("--expanded-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_sha = sha256(args.base_checkpoint)
    raw_map = json.loads(args.raw_map.read_text(encoding="utf-8"))
    expanded_map = json.loads(args.expanded_map.read_text(encoding="utf-8"))
    if set(raw_map) != set(expanded_map):
        raise ValueError("raw and expanded task maps differ")

    rows = {}
    for task in sorted(raw_map):
        source = torch.load(raw_map[task], map_location="cpu")
        expanded = torch.load(expanded_map[task], map_location="cpu")
        source_adapter = source["adapter"]
        expanded_adapter = expanded["adapter"]
        if set(source_adapter) != set(expanded_adapter):
            raise ValueError(f"adapter tensor keys changed for {task}")
        source_tasks = list(source["tasks"])
        expanded_tasks = list(expanded["tasks"])
        non_embedding_exact = True
        embedding_exact = True
        for name, tensor in source_adapter.items():
            target = expanded_adapter[name]
            if name == "arx5_task_embedding.weight":
                for source_index, source_task in enumerate(source_tasks):
                    target_index = expanded_tasks.index(source_task)
                    embedding_exact &= torch.equal(
                        tensor[source_index], target[target_index]
                    )
            else:
                non_embedding_exact &= (
                    tensor.shape == target.shape and torch.equal(tensor, target)
                )
        rows[task] = {
            "source_checkpoint": str(raw_map[task]),
            "expanded_checkpoint": str(expanded_map[task]),
            "source_tasks": len(source_tasks),
            "expanded_tasks": len(expanded_tasks),
            "base_checkpoint_sha256_matches": (
                source["base_checkpoint_sha256"] == base_sha
                and expanded["base_checkpoint_sha256"] == base_sha
            ),
            "adapter_payload_contains_backbone_tensor": any(
                name.startswith("backbone.") for name in expanded_adapter
            ),
            "non_embedding_tensors_exact": bool(non_embedding_exact),
            "existing_task_embedding_rows_exact": bool(embedding_exact),
        }

    payload = {
        "schema": "sparseroute-wam.eiwam-full7-retention-audit.v1",
        "base_checkpoint": str(args.base_checkpoint),
        "base_checkpoint_sha256": base_sha,
        "tasks": rows,
        "all_routes_share_exact_base_checkpoint": all(
            row["base_checkpoint_sha256_matches"] for row in rows.values()
        ),
        "all_non_embedding_tensors_exact": all(
            row["non_embedding_tensors_exact"] for row in rows.values()
        ),
        "all_existing_task_embedding_rows_exact": all(
            row["existing_task_embedding_rows_exact"] for row in rows.values()
        ),
        "all_adapter_payloads_exclude_backbone_tensors": all(
            not row["adapter_payload_contains_backbone_tensor"]
            for row in rows.values()
        ),
    }
    required = (
        payload["all_routes_share_exact_base_checkpoint"]
        and payload["all_non_embedding_tensors_exact"]
        and payload["all_existing_task_embedding_rows_exact"]
        and payload["all_adapter_payloads_exclude_backbone_tensors"]
    )
    payload["retention_gate_passed"] = bool(required)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not required:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
