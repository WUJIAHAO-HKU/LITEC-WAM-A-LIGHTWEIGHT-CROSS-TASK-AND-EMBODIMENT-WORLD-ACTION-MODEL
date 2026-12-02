#!/usr/bin/env python3
"""Print compact metadata from a saved RLBench point-route checkpoint."""

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    value = torch.load(args.checkpoint, map_location="cpu")
    keys = ("schema", "enabled_tasks", "state_dim", "rank", "point_width",
            "queries", "horizon", "gripper_steps", "progress_condition",
            "point_grid_size", "validation_data_used", "test_data_used",
            "selected_parameter_count", "stored_parameter_count")
    print(json.dumps({key: value.get(key) for key in keys}, indent=2))


if __name__ == "__main__":
    main()
