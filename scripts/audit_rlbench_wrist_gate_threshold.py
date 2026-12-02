#!/usr/bin/env python3
"""Threshold audit for the train-only wrist event head on 64..71 only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_eiwam_arx5 import load_torch
from train_rlbench_contact_heatmap_probe import ContactHeatmap
from train_rlbench_wrist_contact_gate import WristContactGate, load_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--gate-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    gate_payload = load_torch(args.gate_checkpoint)
    if (gate_payload.get("schema") != "eiwam.rlbench.wrist-contact-gate.v1"
            or gate_payload.get("test_used") is not False):
        raise ValueError("not a train-only wrist contact gate")
    heatmap_payload = load_torch(gate_payload["heatmap_checkpoint"])
    heatmap = ContactHeatmap().cuda().eval()
    heatmap.load_state_dict(heatmap_payload["state_dict"])
    split = load_split(args.converted_root, range(64, 72), heatmap,
                       heatmap_payload)
    model = WristContactGate().cuda().eval()
    model.load_state_dict(gate_payload["state_dict"])
    scores = []
    with torch.no_grad():
        for start in range(0, len(split["label"]), 64):
            image = split["wrist"][start:start + 64].cuda().float() / 255
            geometry = split["geometry"][start:start + 64].cuda()
            scores.extend(model(image, geometry).sigmoid().cpu().numpy())
    scores = np.asarray(scores)
    phase = split["phase"]
    rows = []
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
        predicted = scores >= threshold
        rows.append({"threshold": threshold,
                     "ready_tpr": float(predicted[phase == "ready"].mean()),
                     "near_false_close_rate": float(predicted[phase == "near"].mean()),
                     "early_false_close_rate": float(predicted[phase == "early"].mean())})
    payload = {"schema": "eiwam.rlbench.wrist-gate-threshold-audit.v1",
               "selection_episode_range": [64, 71], "test_used": False,
               "ready_min_probability": float(scores[phase == "ready"].min()),
               "near_max_probability": float(scores[phase == "near"].max()),
               "early_max_probability": float(scores[phase == "early"].max()),
               "threshold_rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
