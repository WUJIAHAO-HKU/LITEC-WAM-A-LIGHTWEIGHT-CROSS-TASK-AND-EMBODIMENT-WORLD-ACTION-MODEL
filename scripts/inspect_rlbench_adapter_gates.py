#!/usr/bin/env python3
"""Read small architectural diagnostics from an EI-WAM adapter checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    value = torch.load(args.checkpoint, map_location="cpu")
    adapter = value["adapter"]
    report = {
        "checkpoint": str(args.checkpoint),
        "schema": value.get("schema"),
        "task_vocabulary": value.get("task_vocabulary"),
        "config": value.get("ei_config", {}),
        "training_schedule": value.get("training_schedule", {}),
        "gates": {},
    }
    for key in sorted(adapter):
        if key.endswith("_gate") and isinstance(adapter[key], torch.Tensor) and adapter[key].numel() == 1:
            raw = float(adapter[key].item())
            report["gates"][key] = {"raw": raw, "tanh": float(torch.tanh(adapter[key]).item())}
    for key in ("rlbench_isolated_action_down", "rlbench_isolated_action_up"):
        if key in adapter:
            report[key + "_norm_by_task"] = [float(t.norm()) for t in adapter[key]]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
