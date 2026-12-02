#!/usr/bin/env python3
"""Render separately editable-composable images from real PointRoute inference."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def heatmap_layer(weights: np.ndarray, color: tuple[int, int, int],
                  size: int) -> Image.Image:
    values = np.asarray(weights, np.float32).reshape(16, 16)
    values = cv2.resize(values, (size, size), interpolation=cv2.INTER_CUBIC)
    values = np.clip(values, 0, None)
    floor = float(np.quantile(values, 0.80))
    peak = float(np.quantile(values, 0.995))
    if peak > floor:
        values = np.clip((values - floor) / (peak - floor), 0, 1)
    else:
        values.fill(0)
    layer = np.zeros((size, size, 4), np.uint8)
    layer[:, :, :3] = color
    layer[:, :, 3] = np.rint(215 * values ** 1.5).astype(np.uint8)
    return Image.fromarray(layer, "RGBA")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", nargs="+", type=int, required=True)
    parser.add_argument("--policy-log", type=Path, default=None)
    args = parser.parse_args()
    files = sorted(args.diagnostics.glob("*_step*.npz"))
    if not files:
        raise FileNotFoundError("no saved point-route inference samples")
    args.output.mkdir(parents=True, exist_ok=True)
    steps, close_probabilities = [], []
    by_step = {}
    for path in files:
        with np.load(path) as row:
            step = int(row["step"])
            logit_open = float(row["model_output"][6])
            steps.append(step)
            close_probabilities.append(float(1 / (1 + np.exp(np.clip(logit_open, -30, 30)))))
        by_step[step] = path
    for step in args.steps:
        if step not in by_step:
            raise ValueError(f"missing captured inference step {step}")
        with np.load(by_step[step]) as row:
            front = np.asarray(row["front_rgb"], np.uint8)
            wrist = np.asarray(row["wrist_rgb"], np.uint8)
            attention = np.asarray(row["attention"], np.float32)
        if (front.shape != wrist.shape or front.ndim != 3 or front.shape[2] != 3
                or front.shape[0] != front.shape[1]):
            raise ValueError("expected aligned, unmodified square RGB camera frames")
        if attention.shape[1] != 512 or attention.shape[0] < 2:
            raise ValueError("expected two learned queries over front+wrist grids")
        Image.fromarray(front, "RGB").save(args.output / f"global_rgb_step{step:04d}.png")
        Image.fromarray(wrist, "RGB").save(args.output / f"wrist_rgb_step{step:04d}.png")
        for camera, offset in (("global", 0), ("wrist", 256)):
            base = Image.fromarray(front if camera == "global" else wrist, "RGB")
            for name, query, color in (
                ("contact", 0, (209, 73, 91)),
                ("goal", 1, (23, 126, 137)),
            ):
                layer = heatmap_layer(attention[query, offset:offset + 256],
                                      color, front.shape[0])
                layer.save(args.output / f"{name}_attention_{camera}_step{step:04d}.png")
                Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB").save(
                    args.output / f"{name}_preview_{camera}_step{step:04d}.png"
                )
    close_step = None
    if args.policy_log is not None:
        matches = re.findall(r"point-route close latch step=(\d+)",
                             args.policy_log.read_text(encoding="utf-8", errors="replace"))
        if len(matches) == 1:
            close_step = int(matches[0])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(5.0, 2.0))
    fig.subplots_adjust(left=0.16, bottom=0.29, right=0.98, top=0.95)
    ax.plot(steps, close_probabilities, color="#D1495B", linewidth=1.8)
    if close_step is not None:
        ax.axvline(close_step, color="#34495E", linestyle="--", linewidth=1.2,
                   label=f"Executed close (step {close_step})")
        ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set(xlabel="Closed-loop step", ylabel="P(close)",
           xlim=(min(steps), max(steps)), ylim=(-0.02, 1.02))
    ax.grid(axis="y", color="#DCE3E8", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output / "gripper_close_probability.svg")
    fig.savefig(args.output / "gripper_close_probability.png", dpi=300)
    plt.close(fig)
    print(f"captured_steps={len(steps)} selected={args.steps} close_step={close_step}")


if __name__ == "__main__":
    main()
