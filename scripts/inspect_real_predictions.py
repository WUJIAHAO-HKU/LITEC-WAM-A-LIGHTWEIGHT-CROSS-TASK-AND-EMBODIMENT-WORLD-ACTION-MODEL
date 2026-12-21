#!/usr/bin/env python3
"""Render a contact sheet from actual EI-WAM LIBERO prediction tensors."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch


root = Path(sys.argv[1])
output = Path(sys.argv[2])
calls = [160, 170, 180, 190, 200, 210, 220, 230, 238]
fig, axes = plt.subplots(3, len(calls), figsize=(18, 6), constrained_layout=True)
for col, call in enumerate(calls):
    data = torch.load(root / f"prediction_{call:04d}.pt", map_location="cpu")
    current = np.asarray(data["current_rgb"])
    future = data["future_rgb"].float().numpy()
    future = np.clip((future + 1.0) * 127.5, 0, 255).astype(np.uint8)
    events = data["event_probabilities"].float().numpy()
    images = [current, future[0].transpose(1, 2, 0), future[-1].transpose(1, 2, 0)]
    for row, image in enumerate(images):
        axes[row, col].imshow(image)
        axes[row, col].axis("off")
    axes[0, col].set_title(f"call {call}", fontsize=9)
    axes[2, col].text(
        0.5,
        -0.08,
        f"max event p: {events.max(axis=0).round(3).tolist()}",
        transform=axes[2, col].transAxes,
        ha="center",
        va="top",
        fontsize=6,
    )
axes[0, 0].set_ylabel("Current RGB", fontsize=10)
axes[1, 0].set_ylabel("Predicted h=1", fontsize=10)
axes[2, 0].set_ylabel("Predicted h=8", fontsize=10)
fig.savefig(output, dpi=180, bbox_inches="tight", facecolor="white")
