"""Paired clean-state audit for an optional learned on-policy route gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import evaluate, load_torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--max-batches", type=int, default=100)
    args = parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_torch(args.adapter)
    model = policy(args.base_checkpoint, checkpoint, device)
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="val", tasks=args.tasks,
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    loader = DataLoader(data, batch_size=16, shuffle=False, num_workers=0)
    baseline = evaluate(model, loader, device, args.max_batches, 12, 1.0, 0.5)
    gate_checkpoint = load_torch(args.gate)
    if (gate_checkpoint.get("schema") != "sparseroute-wam.rlbench-onpolicy-gate-probe.v1"
        or gate_checkpoint.get("source_split") != "train_only"
        or gate_checkpoint.get("official_validation_used") is not False
        or gate_checkpoint.get("sealed_test_used") is not False):
        raise ValueError("gate lacks train-only provenance")
    weights = gate_checkpoint["model"]
    width = int(weights["1.weight"].shape[0])
    gate = torch.nn.Sequential(
        torch.nn.LayerNorm(model.hidden), torch.nn.Linear(model.hidden, width),
        torch.nn.SiLU(), torch.nn.Linear(width, 1),
    ).to(device)
    gate.load_state_dict(weights, strict=True); gate.eval()
    for parameter in gate.parameters():
        parameter.requires_grad_(False)
    model.onpolicy_route_gate = gate
    gated = evaluate(model, loader, device, args.max_batches, 12, 1.0, 0.5)
    keys = ("samples", "selection_score", "normalized_first_step_mae",
            "gripper_accuracy", "task_macro_gripper_balanced_accuracy",
            "per_task_normalized_first_step_mae")
    print(json.dumps({"tasks": args.tasks,
                      "ungated": {key: baseline[key] for key in keys},
                      "gated": {key: gated[key] for key in keys},
                      "official_validation_used": False,
                      "sealed_test_used": False}, indent=2))


if __name__ == "__main__":
    main()
