#!/usr/bin/env python3
"""Interpolate conservative and aggressive phase49 Spatial0 specialists."""

from __future__ import annotations

import json
from pathlib import Path

import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
LEFT = ROOT / "results/phase49_spatial0_focus/full_s200_lr2e7/model_final.pt"
RIGHT = ROOT / "results/phase49_spatial0_focus/full_s300_lr5e7/model_final.pt"
OUT = ROOT / "results/phase50_narrow_interpolation"


def state_dict(payload: dict) -> dict:
    for key in ("model", "model_state_dict", "state_dict"):
        if key in payload:
            return payload[key]
    raise KeyError("checkpoint has no recognized model state dict")


def main() -> None:
    left = torch.load(LEFT, map_location="cpu", weights_only=False)
    right = torch.load(RIGHT, map_location="cpu", weights_only=False)
    left_state = state_dict(left)
    right_state = state_dict(right)
    if left_state.keys() != right_state.keys():
        raise RuntimeError("checkpoint state dictionaries differ")
    for alpha in (0.25, 0.50, 0.75):
        merged = dict(left)
        merged_state = {}
        for key, value in left_state.items():
            other = right_state[key]
            if torch.is_floating_point(value):
                merged_state[key] = value + alpha * (other - value)
            else:
                merged_state[key] = value.clone()
        state_key = next(key for key in ("model", "model_state_dict", "state_dict") if key in merged)
        merged[state_key] = merged_state
        merged["phase50_interpolation"] = {
            "left": str(LEFT), "right": str(RIGHT), "alpha": alpha
        }
        target = OUT / f"alpha_{int(alpha * 100):02d}" / "model_final.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(merged, target)
        print(json.dumps({"alpha": alpha, "output": str(target), "bytes": target.stat().st_size}))


if __name__ == "__main__":
    main()

