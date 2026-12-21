#!/usr/bin/env python3
"""Read-only compact metadata inspection of one RLBench adapter checkpoint."""

from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    print(json.dumps({
        key: checkpoint.get(key)
        for key in (
            "schema", "ei_config", "training_schedule", "base_checkpoint",
            "manifest", "parameter_counts", "recommended_inference", "step",
        )
    }, indent=2))


if __name__ == "__main__":
    main()
