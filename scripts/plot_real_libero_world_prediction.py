#!/usr/bin/env python3
"""Plot native future-frame, event, and sparse-route outputs from EI-WAM."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--output-stem", type=Path, required=True)
    args = parser.parse_args()

    data = torch.load(args.prediction, map_location="cpu")
    current = np.asarray(data["current_rgb"])
    wrist = np.asarray(data["current_wrist_rgb"])
    future = data["future_rgb"].float().numpy()
    future = np.clip((future + 1.0) * 127.5, 0, 255).astype(np.uint8)
    event = data["event_probabilities"].float().numpy()
    route_probability = data["route_logits"].float().softmax(-1).numpy().T
    routes = data["route_indices"].numpy()
    horizon = np.arange(1, future.shape[0] + 1)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig = plt.figure(figsize=(15.8, 8.2), facecolor="white")
    outer = GridSpec(
        3,
        2,
        figure=fig,
        width_ratios=[2.2, 9.8],
        height_ratios=[3.4, 2.15, 2.35],
        left=0.045,
        right=0.985,
        top=0.88,
        bottom=0.10,
        wspace=0.15,
        hspace=0.44,
    )

    observation_grid = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[:, 0], hspace=0.18)
    for slot, image, label in (
        (observation_grid[0], current, "Global RGB input"),
        (observation_grid[1], wrist, "Wrist RGB input"),
    ):
        ax = fig.add_subplot(slot)
        ax.imshow(image, interpolation="nearest")
        ax.set_title(label, fontweight="bold", color="#23364D", pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
            spine.set_edgecolor("#AAB6C3")

    future_grid = GridSpecFromSubplotSpec(
        1, future.shape[0], subplot_spec=outer[0, 1], wspace=0.06
    )
    for index in range(future.shape[0]):
        ax = fig.add_subplot(future_grid[index])
        ax.imshow(future[index].transpose(1, 2, 0), interpolation="nearest")
        ax.set_title(rf"$t+{index + 1}$", pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_edgecolor("#B7C1CC")
        if index == 0:
            ax.text(
                -0.06,
                1.18,
                "Native predicted future RGB (64×64)",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#23364D",
            )

    ax_event = fig.add_subplot(outer[1, 1])
    colors = ["#2878B5", "#6C5B9E", "#D85C41"]
    labels = ["reward", "done", "gripper closed"]
    for channel, (label, color) in enumerate(zip(labels, colors)):
        ax_event.semilogy(
            horizon,
            np.clip(event[:, channel], 1e-6, 1.0),
            marker="o",
            markersize=4.3,
            linewidth=1.7,
            color=color,
            label=label,
        )
    ax_event.axhline(0.5, color="#7D8792", linestyle="--", linewidth=0.9)
    ax_event.set_xlim(0.75, future.shape[0] + 0.25)
    ax_event.set_ylim(1e-6, 1.2)
    ax_event.set_xticks(horizon)
    ax_event.set_xlabel("Predicted horizon step")
    ax_event.set_ylabel("Event probability (log scale)")
    ax_event.set_title("Event-head probabilities (direct sigmoid of logits)", loc="left", fontweight="bold")
    ax_event.grid(True, which="major", color="#C8D0D8", alpha=0.45, linewidth=0.7)
    ax_event.legend(frameon=False, ncol=3, loc="upper right")
    peak_step = int(np.argmax(event[:, 2]))
    ax_event.annotate(
        f"gripper closed = {event[peak_step, 2]:.3f}",
        xy=(peak_step + 1, event[peak_step, 2]),
        xytext=(peak_step + 1.25, 0.12),
        arrowprops={"arrowstyle": "->", "color": "#D85C41", "lw": 1.0},
        color="#A63D2A",
        fontsize=8,
    )

    ax_route = fig.add_subplot(outer[2, 1])
    image = ax_route.imshow(
        route_probability,
        aspect="auto",
        origin="lower",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax_route.set_xticks(np.arange(future.shape[0]), horizon)
    ax_route.set_yticks(np.arange(route_probability.shape[0]), [f"E{i}" for i in range(route_probability.shape[0])])
    ax_route.set_xlabel("Predicted horizon step")
    ax_route.set_ylabel("Sparse expert")
    ax_route.set_title("Lightweight action routing: expert probabilities and selected top-2", loc="left", fontweight="bold")
    for step in range(routes.shape[0]):
        for rank, expert in enumerate(routes[step]):
            ax_route.scatter(
                step,
                expert,
                s=43 if rank == 0 else 28,
                facecolors="none",
                edgecolors="#D85C41" if rank == 0 else "#F0B44D",
                linewidths=1.35,
            )
    colorbar = fig.colorbar(image, ax=ax_route, fraction=0.022, pad=0.015)
    colorbar.set_label("Routing probability")

    fig.suptitle(
        "EI-WAM Real Inference on a Successful LIBERO Rollout",
        x=0.045,
        y=0.975,
        ha="left",
        fontsize=15,
        fontweight="bold",
        color="#18283B",
    )
    fig.text(
        0.045,
        0.932,
        "LIBERO-Object Task 9 · “pick up the orange juice and place it in the basket” "
        f"· action call {data['action_call']} · evaluator result: SUCCESS (1/1)",
        ha="left",
        fontsize=9.2,
        color="#526170",
    )
    fig.text(
        0.045,
        0.035,
        "All visual predictions, event probabilities, and routes are direct checkpoint outputs. "
        "Future RGB is the native 64×64 decoder output, enlarged only for display; no generative post-processing.",
        ha="left",
        fontsize=8,
        color="#526170",
    )

    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(
            args.output_stem.with_suffix(suffix),
            dpi=300 if suffix == ".png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
