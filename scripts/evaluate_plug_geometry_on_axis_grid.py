#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import train_phase1356_rlbench_plug_spatial_geometry as spatial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    args = parser.parse_args()
    loaded = spatial.load_data(args.data_root, max_episode_index=63)
    front, wrist, state, front_uv, wrist_uv, geometry = loaded[:6]
    episode, distance, contact_state, _ = loaded[8:]
    ids = np.arange(len(episode), dtype=np.int64)
    for path in args.checkpoint:
        payload = torch.load(path, map_location="cpu")
        factorized = payload["schema"].endswith("factorized-spatial-geometry.v2")
        model = (
            spatial.FactorizedPlugSpatialGeometry()
            if factorized else spatial.PlugSpatialGeometry()
        )
        model.load_state_dict(payload["state_dict"])
        model.cuda().eval()
        prediction, front_prediction, wrist_prediction = spatial.predict(
            model, loaded, ids
        )
        metrics = spatial.metric_rows(
            prediction, geometry.numpy(), distance,
            front_prediction, front_uv.numpy(),
            wrist_prediction, wrist_uv.numpy(), contact_state,
        )
        print(json.dumps({
            "checkpoint": str(path),
            "training_episode_indices": payload.get("training_episode_indices"),
            "axis_grid_was_training_data": str(args.data_root) in payload.get(
                "additional_data_roots", []
            ),
            "metrics": metrics,
        }))


if __name__ == "__main__":
    main()
