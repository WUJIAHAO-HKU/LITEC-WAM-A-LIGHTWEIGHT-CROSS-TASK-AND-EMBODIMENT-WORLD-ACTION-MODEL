#!/usr/bin/env python3
"""Prove that disabling a learned task-action route restores the base adapter exactly."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sparseroute_wam.models import RLBenchIsolatedSparseRouteWAM
from train_eiwam_arx5 import backbone_fingerprint, build_backbone, file_sha256, load_torch
from train_eiwam_rlbench_corrections import CorrectionDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-adapter", type=Path, required=True)
    parser.add_argument("--routed-adapter", type=Path, required=True)
    parser.add_argument("--formal-manifest", type=Path, required=True)
    parser.add_argument("--correction-manifest", type=Path, required=True)
    parser.add_argument("--episode", type=int, default=0)
    return parser.parse_args()


def build(checkpoint: dict) -> RLBenchIsolatedSparseRouteWAM:
    base_path = Path(checkpoint["base_checkpoint"])
    if file_sha256(base_path) != checkpoint["base_checkpoint_sha256"]:
        raise ValueError("adapter/base SHA256 mismatch")
    base_checkpoint = load_torch(base_path)
    config = checkpoint["ei_config"]
    model = RLBenchIsolatedSparseRouteWAM(
        build_backbone(base_checkpoint),
        rlbench_tasks=int(config["rlbench_tasks"]),
        rlbench_state_dim=int(config["rlbench_state_dim"]),
        latent_action_dim=int(config["latent_action_dim"]),
        adapter_rank=int(config["adapter_rank"]),
        phase_classes=int(config["phase_classes"]),
        spatial_grid_size=int(config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(config.get("task_action_rank", 0)),
    )
    model.load_adapter_state_dict(checkpoint["adapter"], strict=True)
    return model.eval()


def main() -> None:
    args = parse_args()
    base_checkpoint = load_torch(args.base_adapter)
    routed_checkpoint = load_torch(args.routed_adapter)
    if int(base_checkpoint["ei_config"].get("task_action_rank", 0)) != 0:
        raise ValueError("base adapter unexpectedly contains a task-action route")
    if int(routed_checkpoint["ei_config"].get("task_action_rank", 0)) <= 0:
        raise ValueError("routed adapter has no task-action route")
    if base_checkpoint["base_checkpoint_sha256"] != routed_checkpoint["base_checkpoint_sha256"]:
        raise ValueError("base and routed adapters reference different shared backbones")

    common_keys = set(base_checkpoint["adapter"]) & set(routed_checkpoint["adapter"])
    changed_common = [
        key
        for key in sorted(common_keys)
        if not key.startswith("rlbench_task_action_")
        and not torch.equal(base_checkpoint["adapter"][key], routed_checkpoint["adapter"][key])
    ]
    if changed_common:
        raise RuntimeError(f"non-task-action adapter tensors changed: {changed_common}")

    formal = json.loads(args.formal_manifest.read_text())
    routed_model = build(routed_checkpoint)
    base_model = build(base_checkpoint)
    spatial_grid_size = int(base_checkpoint["ei_config"].get("spatial_grid_size", 0))
    dataset = CorrectionDataset(
        args.correction_manifest, formal, {args.episode}, spatial_grid_size
    )
    batch = next(iter(DataLoader(dataset, batch_size=1, shuffle=False)))
    with torch.no_grad():
        base_output = base_model.sample_rlbench_actions(
            batch, steps=1, anchor_weight=1.0
        )
        disabled_output = routed_model.sample_rlbench_actions(
            batch, steps=1, anchor_weight=1.0, task_action_scale=0.0
        )
        enabled_output = routed_model.sample_rlbench_actions(
            batch, steps=1, anchor_weight=1.0, task_action_scale=1.0
        )
    disabled_max_abs = float((disabled_output - base_output).abs().max())
    enabled_max_abs = float((enabled_output - base_output).abs().max())
    if disabled_max_abs != 0.0:
        raise RuntimeError(f"disabled route is not exactly base-equivalent: {disabled_max_abs}")
    if enabled_max_abs <= 0.0:
        raise RuntimeError("enabled route did not alter the target-task action")
    if backbone_fingerprint(base_model.backbone) != backbone_fingerprint(routed_model.backbone):
        raise RuntimeError("shared backbone fingerprints differ")
    print(
        json.dumps(
            {
                "schema": "sparseroute-wam.rlbench-task-action-gate-audit.v1",
                "base_adapter_sha256": file_sha256(args.base_adapter),
                "routed_adapter_sha256": file_sha256(args.routed_adapter),
                "correction_manifest_sha256": file_sha256(args.correction_manifest),
                "episode": args.episode,
                "non_task_action_adapter_tensors_unchanged": True,
                "shared_backbone_fingerprint_equal": True,
                "disabled_route_max_abs_action_difference": disabled_max_abs,
                "enabled_route_max_abs_action_difference": enabled_max_abs,
                "exact_base_equivalence_when_disabled": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
