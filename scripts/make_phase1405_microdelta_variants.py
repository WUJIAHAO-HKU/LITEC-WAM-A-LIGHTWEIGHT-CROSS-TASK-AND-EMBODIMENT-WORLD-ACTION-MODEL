#!/usr/bin/env python3
"""Create audited inference-scale variants of one trained world residual."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    source = torch.load(args.source, map_location="cpu", weights_only=False)
    for tag, max_delta in (("d0005", 0.005), ("d0010", 0.010)):
        payload = dict(source)
        payload["adapter_config"] = dict(source["adapter_config"])
        payload["adapter_config"]["max_delta"] = max_delta
        payload["inference_scale_ablation"] = {
            "source": str(args.source.resolve()),
            "trained_max_delta": float(source["adapter_config"]["max_delta"]),
            "deployed_max_delta": max_delta,
            "weights_changed": False,
        }
        torch.save(payload, args.output_root / f"{tag}.pt")


if __name__ == "__main__":
    main()
