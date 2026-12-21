#!/usr/bin/env python3
"""Build deterministic checkpoint interpolations for Phase36 closed-loop screening."""

import copy
import json
from pathlib import Path

import torch


ROOT = Path("results/phase36_interpolation")
PAIRS = {
    "spatial4": (
        Path("results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt"),
        Path("results/phase36_focused_recovery/spatial4_flow_s800/model_final.pt"),
    ),
    "spatial7": (
        Path("results/phase32_contact_breakthrough/full_s800_lr5e6/model_final.pt"),
        Path("results/phase36_focused_recovery/spatial7_full_s800/model_final.pt"),
    ),
}
ALPHAS = (0.25, 0.5, 0.75)


def blend(name: str, current_path: Path, trained_path: Path, alpha: float):
    current = torch.load(current_path, map_location="cpu")
    trained = torch.load(trained_path, map_location="cpu")
    if current["model_config"] != trained["model_config"]:
        raise RuntimeError(f"model config mismatch for {name}")
    if current["model"].keys() != trained["model"].keys():
        raise RuntimeError(f"model key mismatch for {name}")
    output = copy.deepcopy(current)
    changed = 0
    for key, left in current["model"].items():
        right = trained["model"][key]
        if left.shape != right.shape or left.dtype != right.dtype:
            raise RuntimeError(f"tensor mismatch for {name}:{key}")
        if left.is_floating_point():
            value = left.to(torch.float64).lerp(right.to(torch.float64), alpha).to(left.dtype)
            output["model"][key] = value
            changed += int(not torch.equal(left, value))
        elif not torch.equal(left, right):
            raise RuntimeError(f"non-floating state differs for {name}:{key}")
    label = f"alpha{int(alpha * 100):02d}"
    directory = ROOT / f"{name}_{label}"
    directory.mkdir(parents=True, exist_ok=False)
    checkpoint = directory / "model_final.pt"
    torch.save(output, checkpoint)
    metadata = {
        "schema_version": "phase36-checkpoint-interpolation-v1",
        "task": name,
        "alpha_trained": alpha,
        "alpha_current": 1.0 - alpha,
        "current_checkpoint": str(current_path),
        "trained_checkpoint": str(trained_path),
        "floating_tensors_changed": changed,
        "output_checkpoint": str(checkpoint),
        "bytes": checkpoint.stat().st_size,
    }
    (directory / "interpolation.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False))


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    for name, (current, trained) in PAIRS.items():
        for alpha in ALPHAS:
            blend(name, current, trained, alpha)


if __name__ == "__main__":
    main()
