#!/usr/bin/env python3
"""Full-checkpoint LIBERO bypass audit for RLBench and ARX5 adapter wrappers."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from sparseroute_wam.models import (
    EmbodimentIsolatedSparseRouteWAM,
    RLBenchIsolatedSparseRouteWAM,
)
from train_eiwam_arx5 import backbone_fingerprint, build_backbone, load_torch


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_libero_batch(config: dict, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    batch = {
        "context_rgb": torch.randn(
            1, int(config["context_frames"]), 3, 64, 64, generator=generator
        ),
        "context_wrist": torch.randn(
            1, int(config["context_frames"]), 3, 64, 64, generator=generator
        ),
        "robot_state": torch.randn(
            1,
            int(config["context_frames"]),
            int(config["state_dim"]),
            generator=generator,
        ),
        "future_actions": torch.randn(
            1,
            int(config["horizon"]),
            int(config["action_dim"]),
            generator=generator,
        ),
    }
    if config.get("language_mode") == "tokens":
        batch["language_tokens"] = torch.zeros((1, 1), dtype=torch.long)
        batch["language_mask"] = torch.ones((1, 1), dtype=torch.bool)
    else:
        batch["language_features"] = torch.randn(
            1, int(config["hidden"]), generator=generator
        )
    return batch


def forward(model, batch: dict[str, torch.Tensor], seed: int) -> dict[str, torch.Tensor]:
    model.eval()
    torch.manual_seed(seed)
    with torch.no_grad():
        output = model.forward_libero(batch) if hasattr(model, "forward_libero") else model(batch)
    return {key: value.detach().cpu().clone() for key, value in output.items()}


def compare(reference: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]) -> dict:
    if set(reference) != set(candidate):
        raise RuntimeError("LIBERO output key sets differ")
    per_key = {}
    for key in sorted(reference):
        left, right = reference[key], candidate[key]
        if left.shape != right.shape:
            raise RuntimeError(f"LIBERO output shape differs for {key}")
        difference = (left - right).abs()
        per_key[key] = {
            "shape": list(left.shape),
            "max_abs_difference": float(difference.max()) if difference.numel() else 0.0,
            "exact": torch.equal(left, right),
        }
    return {
        "all_outputs_exact": all(item["exact"] for item in per_key.values()),
        "maximum_absolute_difference": max(
            item["max_abs_difference"] for item in per_key.values()
        ),
        "per_output": per_key,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--rlbench-checkpoint", type=Path, required=True)
    parser.add_argument("--arx5-checkpoint", type=Path, required=True)
    parser.add_argument("--arx5-task", required=True)
    parser.add_argument("--seed", type=int, default=20260902)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    base_checkpoint = load_torch(args.base_checkpoint)
    config = base_checkpoint["model_config"]
    batch = make_libero_batch(config, args.seed)
    base = build_backbone(base_checkpoint)
    base_fingerprint = backbone_fingerprint(base)
    reference = forward(base, batch, args.seed)

    rlbench_checkpoint = load_torch(args.rlbench_checkpoint)
    rlbench_config = rlbench_checkpoint["ei_config"]
    rlbench = RLBenchIsolatedSparseRouteWAM(
        build_backbone(base_checkpoint),
        rlbench_tasks=int(rlbench_config["rlbench_tasks"]),
        rlbench_state_dim=int(rlbench_config["rlbench_state_dim"]),
        latent_action_dim=int(rlbench_config["latent_action_dim"]),
        adapter_rank=int(rlbench_config["adapter_rank"]),
        phase_classes=int(rlbench_config["phase_classes"]),
        spatial_grid_size=int(rlbench_config.get("spatial_grid_size", 0)),
        spatial_encoder_kind=str(rlbench_config.get("spatial_encoder_kind", "flat")),
        task_action_rank=int(rlbench_config.get("task_action_rank", 0)),
    )
    rlbench.load_adapter_state_dict(rlbench_checkpoint["adapter"], strict=True)
    rlbench_comparison = compare(reference, forward(rlbench, batch, args.seed))

    arx5_checkpoint = load_torch(args.arx5_checkpoint)
    arx5_config = arx5_checkpoint["ei_config"]
    arx5 = EmbodimentIsolatedSparseRouteWAM(
        build_backbone(base_checkpoint),
        arx5_tasks=int(arx5_config["arx5_tasks"]),
        arx5_state_dim=int(arx5_config["arx5_state_dim"]),
        latent_action_dim=int(arx5_config["latent_action_dim"]),
        adapter_rank=int(arx5_config["adapter_rank"]),
        phase_classes=int(arx5_config["phase_classes"]),
    )
    arx5.load_adapter_state_dict(arx5_checkpoint["adapter"], strict=True)
    arx5_comparison = compare(reference, forward(arx5, batch, args.seed))

    payload = {
        "schema": "sparseroute-wam.fullsize-cross-embodiment-runtime-audit.v1",
        "seed": args.seed,
        "rng_reset_before_each_forward": True,
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
        "base_backbone_fingerprint": base_fingerprint,
        "rlbench_checkpoint": str(args.rlbench_checkpoint.resolve()),
        "rlbench_checkpoint_sha256": file_sha256(args.rlbench_checkpoint),
        "rlbench_backbone_fingerprint_equal": backbone_fingerprint(rlbench.backbone)
        == base_fingerprint,
        "rlbench_libero_output": rlbench_comparison,
        "arx5_task": args.arx5_task,
        "arx5_checkpoint": str(args.arx5_checkpoint.resolve()),
        "arx5_checkpoint_sha256": file_sha256(args.arx5_checkpoint),
        "arx5_backbone_fingerprint_equal": backbone_fingerprint(arx5.backbone)
        == base_fingerprint,
        "arx5_libero_output": arx5_comparison,
        "fullsize_runtime_isolation_passed": (
            rlbench_comparison["all_outputs_exact"]
            and arx5_comparison["all_outputs_exact"]
            and backbone_fingerprint(rlbench.backbone) == base_fingerprint
            and backbone_fingerprint(arx5.backbone) == base_fingerprint
        ),
        "scope_boundary": (
            "full-size fixed-input runtime equivalence; empirical LIBERO closed-loop "
            "retention still requires the original evaluator contract"
        ),
    }
    if not payload["fullsize_runtime_isolation_passed"]:
        raise RuntimeError(json.dumps(payload, indent=2))
    encoded = json.dumps(payload, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(encoded)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
