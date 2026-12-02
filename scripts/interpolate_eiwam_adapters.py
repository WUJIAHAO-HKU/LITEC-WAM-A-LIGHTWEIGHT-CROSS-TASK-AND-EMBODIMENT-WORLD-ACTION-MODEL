#!/usr/bin/env python3
"""Create deterministic weight-space line-search candidates between EI adapters."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch


def load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    left = load(args.left)
    right = load(args.right)
    for key in ("schema", "ei_config", "base_checkpoint_sha256", "tasks"):
        if left.get(key) != right.get(key):
            raise ValueError(f"checkpoint mismatch for {key}")
    if set(left["adapter"]) != set(right["adapter"]):
        raise ValueError("adapter state keys differ")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for alpha in args.alphas:
        payload = copy.deepcopy(right)
        interpolated = {}
        for name, left_value in left["adapter"].items():
            right_value = right["adapter"][name]
            if left_value.shape != right_value.shape or left_value.dtype != right_value.dtype:
                raise ValueError(f"adapter tensor mismatch: {name}")
            if torch.is_floating_point(left_value):
                interpolated[name] = left_value + (right_value - left_value) * alpha
            else:
                if not torch.equal(left_value, right_value):
                    raise ValueError(f"non-floating adapter tensor differs: {name}")
                interpolated[name] = right_value.clone()
        payload["adapter"] = interpolated
        payload["interpolation"] = {
            "left": str(args.left.resolve()),
            "right": str(args.right.resolve()),
            "alpha": alpha,
            "formula": "left + alpha * (right - left)",
        }
        label = f"{alpha:g}".replace("-", "m").replace(".", "p")
        output = args.output_dir / f"adapter_alpha_{label}.pt"
        torch.save(payload, output)
        manifest.append({"alpha": alpha, "checkpoint": str(output)})
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
