#!/usr/bin/env python3
"""Export separate, genuine LIBERO EI-WAM inference outputs for Figure 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def save_plot(fig: plt.Figure, stem: Path) -> None:
    for suffix in (".svg", ".png"):
        fig.savefig(stem.with_suffix(suffix), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = torch.load(args.prediction, map_location="cpu")
    assert data["schema"] and data["future_rgb"].shape == (8, 3, 64, 64)
    Image.fromarray(np.asarray(data["current_rgb"], dtype=np.uint8)).save(args.output_dir / "global_rgb_native64.png")
    Image.fromarray(np.asarray(data["current_wrist_rgb"], dtype=np.uint8)).save(args.output_dir / "wrist_rgb_native64.png")

    future = np.clip((data["future_rgb"].float().numpy() + 1) * 127.5, 0, 255).astype(np.uint8)
    for index, frame in enumerate(future, 1):
        Image.fromarray(frame.transpose(1, 2, 0)).save(args.output_dir / f"predicted_future_tplus{index}_native64.png")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none"})
    horizon = np.arange(1, 9)
    event = data["event_probabilities"].float().numpy()
    fig, ax = plt.subplots(figsize=(4.2, 2.15))
    for i, (label, color) in enumerate(zip(("reward", "done", "gripper closed"), ("#2878B5", "#6C5B9E", "#D85C41"))):
        ax.semilogy(horizon, np.clip(event[:, i], 1e-6, 1), marker="o", markersize=3.2, linewidth=1.4, label=label, color=color)
    ax.axhline(0.5, color="#8B98A6", linestyle="--", linewidth=0.7)
    ax.set(xlim=(0.8, 8.2), ylim=(1e-6, 1.2), xticks=horizon, xlabel="Predicted horizon step", ylabel="Event probability")
    ax.grid(True, which="major", color="#C8D0D8", alpha=0.35)
    ax.legend(frameon=False, fontsize=6.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    save_plot(fig, args.output_dir / "event_probabilities")

    route = data["route_logits"].float().softmax(-1).numpy().T
    selected = data["route_indices"].numpy()
    fig, ax = plt.subplots(figsize=(4.2, 2.15))
    im = ax.imshow(route, aspect="auto", origin="lower", cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=np.arange(8), xticklabels=horizon, yticks=np.arange(8), yticklabels=[f"E{i}" for i in range(8)], xlabel="Predicted horizon step", ylabel="Expert")
    for step, experts in enumerate(selected):
        for rank, expert in enumerate(experts):
            ax.scatter(step, expert, s=28 if rank == 0 else 19, facecolors="none", edgecolors="#D85C41" if rank == 0 else "#F0B44D", linewidths=1)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Route probability")
    save_plot(fig, args.output_dir / "sparse_route_probabilities")

    metadata = {
        "source_prediction": str(args.prediction.resolve()),
        "source_schema": data["schema"],
        "instruction": data["instruction"],
        "episode_seed": int(data["episode_seed"]),
        "action_call": int(data["action_call"]),
        "image_note": "Future frames are direct native 64x64 decoder outputs. No generative enhancement.",
        "plot_note": "Event and route plots are generated directly from this prediction tensor.",
    }
    (args.output_dir / "sources.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
