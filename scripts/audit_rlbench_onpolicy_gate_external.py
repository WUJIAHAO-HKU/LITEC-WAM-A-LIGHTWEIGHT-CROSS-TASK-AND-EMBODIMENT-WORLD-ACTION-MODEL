"""Audit a frozen route gate on on-policy handoffs excluded from its training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from assert_rlbench_task_isolation import policy
from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset
from train_eiwam_rlbench import load_torch
from train_rlbench_onpolicy_gate_probe import choose_windows, encode_windows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--feature-cache-root", type=Path, required=True)
    parser.add_argument("--spatial-cache-root", type=Path, required=True)
    parser.add_argument("--highres-spatial-cache-root", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--handoff-steps", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_torch(args.adapter)
    model = policy(args.base_checkpoint, checkpoint, device)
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
    dataset = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=[args.task],
        feature_cache_root=args.feature_cache_root,
        spatial_cache_root=args.spatial_cache_root, spatial_grid_size=16,
        highres_spatial_cache_root=args.highres_spatial_cache_root,
        highres_query_grid_size=32,
    )
    groups = choose_windows(dataset, args.handoff_steps, 4)
    report = {}
    for phase in ("positive", "recovered"):
        indices = groups[f"train_{phase}"] + groups[f"select_{phase}"]
        encoded = encode_windows(dataset, indices, model, device, 64)
        with torch.no_grad():
            confidence = torch.sigmoid(gate(encoded.to(device))).cpu().flatten()
        report[phase] = {"samples": len(indices),
                         "mean_gate_probability": float(confidence.mean()),
                         "fraction_gate_on": float((confidence >= 0.5).float().mean())}
    print(json.dumps({"task": args.task, "independent_onpolicy_source": True,
                      "source_split": "train_only", "official_validation_used": False,
                      "sealed_test_used": False, **report}, indent=2))


if __name__ == "__main__":
    main()
