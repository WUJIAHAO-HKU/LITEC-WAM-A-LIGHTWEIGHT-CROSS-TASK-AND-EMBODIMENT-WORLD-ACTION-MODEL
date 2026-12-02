#!/usr/bin/env python3
"""Audit parameter-level isolation across LIBERO base, ARX5, and RLBench routes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("adapter"), dict):
        raise ValueError(f"checkpoint has no adapter dictionary: {path}")
    return checkpoint


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def audit(
    root: Path,
    base_checkpoint: Path,
    rlbench_checkpoint: Path,
    arx5_adapter_map: Path,
    arx5_retention_audit: Path,
) -> dict:
    root = root.resolve()
    base_checkpoint = resolve(root, base_checkpoint).resolve()
    rlbench_checkpoint = resolve(root, rlbench_checkpoint).resolve()
    arx5_adapter_map = resolve(root, arx5_adapter_map).resolve()
    arx5_retention_audit = resolve(root, arx5_retention_audit).resolve()
    base_sha = file_sha256(base_checkpoint)

    rlbench = load_checkpoint(rlbench_checkpoint)
    rlbench_keys = sorted(str(key) for key in rlbench["adapter"])
    rlbench_namespace_isolated = bool(rlbench_keys) and all(
        key.startswith("rlbench_") for key in rlbench_keys
    )
    rlbench_base_matches = rlbench.get("base_checkpoint_sha256") == base_sha

    adapter_map = json.loads(arx5_adapter_map.read_text())
    if not isinstance(adapter_map, dict) or not adapter_map:
        raise ValueError("ARX5 adapter map is empty")
    arx5 = {}
    for task, value in sorted(adapter_map.items()):
        path = resolve(root, value).resolve()
        checkpoint = load_checkpoint(path)
        keys = sorted(str(key) for key in checkpoint["adapter"])
        arx5[task] = {
            "checkpoint": str(path),
            "checkpoint_sha256": file_sha256(path),
            "base_checkpoint_sha256": checkpoint.get("base_checkpoint_sha256"),
            "base_checkpoint_sha256_matches": checkpoint.get("base_checkpoint_sha256")
            == base_sha,
            "adapter_tensor_count": len(keys),
            "adapter_namespace_isolated": bool(keys)
            and all(key.startswith("arx5_") for key in keys),
            "contains_rlbench_tensor": any(key.startswith("rlbench_") for key in keys),
        }

    prior = json.loads(arx5_retention_audit.read_text())
    prior_gate = (
        prior.get("retention_gate_passed") is True
        and prior.get("all_routes_share_exact_base_checkpoint") is True
        and prior.get("all_non_embedding_tensors_exact") is True
        and prior.get("all_existing_task_embedding_rows_exact") is True
        and prior.get("all_adapter_payloads_exclude_backbone_tensors") is True
        and prior.get("base_checkpoint_sha256") == base_sha
    )
    all_arx5_base_matches = all(
        item["base_checkpoint_sha256_matches"] for item in arx5.values()
    )
    all_arx5_namespaces_isolated = all(
        item["adapter_namespace_isolated"] and not item["contains_rlbench_tensor"]
        for item in arx5.values()
    )
    namespace_sets_disjoint = not (
        set(rlbench_keys)
        & {
            key
            for item in adapter_map.values()
            for key in load_checkpoint(resolve(root, item))["adapter"]
        }
    )
    passed = all(
        (
            rlbench_base_matches,
            rlbench_namespace_isolated,
            all_arx5_base_matches,
            all_arx5_namespaces_isolated,
            namespace_sets_disjoint,
            prior_gate,
            rlbench.get("test_data_used") is False,
        )
    )
    payload = {
        "schema": "sparseroute-wam.cross-embodiment-parameter-retention-audit.v1",
        "base_checkpoint": str(base_checkpoint),
        "base_checkpoint_sha256": base_sha,
        "libero_base_preserved_by_reference": True,
        "rlbench": {
            "checkpoint": str(rlbench_checkpoint),
            "checkpoint_sha256": file_sha256(rlbench_checkpoint),
            "base_checkpoint_sha256_matches": rlbench_base_matches,
            "adapter_tensor_count": len(rlbench_keys),
            "adapter_namespace_isolated": rlbench_namespace_isolated,
            "test_data_used": rlbench.get("test_data_used"),
        },
        "arx5": arx5,
        "arx5_prior_retention_audit": str(arx5_retention_audit),
        "arx5_prior_retention_audit_sha256": file_sha256(arx5_retention_audit),
        "arx5_prior_retention_gate_passed": prior_gate,
        "all_routes_share_exact_base_checkpoint": rlbench_base_matches
        and all_arx5_base_matches,
        "all_adapter_namespaces_isolated": rlbench_namespace_isolated
        and all_arx5_namespaces_isolated,
        "rlbench_arx5_adapter_key_sets_disjoint": namespace_sets_disjoint,
        "parameter_level_retention_gate_passed": passed,
        "behavioral_retention_status": (
            "parameter isolation is proven; fixed LIBERO closed-loop replay remains "
            "required for empirical behavioral retention"
        ),
    }
    if not passed:
        raise RuntimeError(json.dumps(payload, indent=2))
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--rlbench-checkpoint", type=Path, required=True)
    parser.add_argument("--arx5-adapter-map", type=Path, required=True)
    parser.add_argument("--arx5-retention-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = audit(
        args.root,
        args.base_checkpoint,
        args.rlbench_checkpoint,
        args.arx5_adapter_map,
        args.arx5_retention_audit,
    )
    encoded = json.dumps(payload, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(encoded)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
