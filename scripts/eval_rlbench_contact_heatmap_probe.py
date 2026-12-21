#!/usr/bin/env python3
"""Inspect train-only heatmap predictions on the offline selection split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from train_rlbench_contact_heatmap_probe import (
    ContactHeatmap, expected_pixel, load_split, unproject_at_height,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    payload = torch.load(args.checkpoint, map_location="cpu")
    if payload["schema"] != "eiwam.rlbench.contact-heatmap-probe.v1":
        raise ValueError("unexpected heatmap checkpoint schema")
    intrinsic = payload["intrinsic"]
    camera_to_world = payload["camera_to_world"]
    mean_z = payload["mean_z"]
    split = load_split(args.converted_root, range(64, 72), intrinsic, camera_to_world)
    model = ContactHeatmap().cuda().eval()
    model.load_state_dict(payload["state_dict"])
    images, pixels, poses, origins = split
    with torch.no_grad():
        logits = model(images.cuda())
        side = int(logits.shape[1] ** 0.5)
        pixel_stride = 128 / side
        probabilities = logits.softmax(dim=-1).reshape(-1, side, side)
        global_mean = expected_pixel(logits).cpu().numpy()
        argmax_index = logits.argmax(dim=-1)
        argmax_pixel = torch.stack((argmax_index % side,
                                    torch.div(argmax_index, side, rounding_mode="trunc")),
                                   dim=-1).float().add_(0.5).mul_(pixel_stride).cpu().numpy()
        local_mean = []
        yy, xx = torch.meshgrid(torch.arange(side, device="cuda"),
                                torch.arange(side, device="cuda"), indexing="ij")
        lattice = torch.stack(((xx.float() + 0.5) * pixel_stride,
                               (yy.float() + 0.5) * pixel_stride), dim=-1)
        for position, peak in enumerate(argmax_index):
            row, column = int(peak) // side, int(peak) % side
            mask = ((yy - row).abs() <= 2) & ((xx - column).abs() <= 2)
            local_probability = probabilities[position] * mask
            local_probability = local_probability / local_probability.sum()
            local_mean.append((local_probability[..., None] * lattice).sum((0, 1)))
        local_mean = torch.stack(local_mean).cpu().numpy()
    decoded = {"global_mean": global_mean, "argmax": argmax_pixel,
               "local_peak_mean": local_mean}
    rows = []
    sheet = Image.new("RGB", (4 * 256, 2 * 256), "white")
    for rank, index in enumerate(range(64, 72)):
        position = rank * 6
        prediction = global_mean[position]
        target = pixels[position].numpy()
        mode_results = {}
        for mode, values in decoded.items():
            point = values[position]
            xyz = unproject_at_height(point, mean_z, intrinsic, camera_to_world)
            mode_results[mode] = {
                "predicted_pixel": point.tolist(),
                "pixel_error": float(np.linalg.norm(point - target)),
                "world_error_mm": float(np.linalg.norm(xyz - poses[position].numpy()) * 1000),
                "predicted_xyz": xyz.tolist()}
        error_mm = mode_results["global_mean"]["world_error_mm"]
        rows.append({"episode": index, "target_pixel": target.tolist(),
                     "target_xyz": poses[position].numpy().tolist(),
                     "modes": mode_results})
        raw = args.converted_root / f"pick_and_lift__variation0__episode{index}"
        view = Image.open(raw / "head_images" / "000000.png").convert("RGB")
        view = view.resize((256, 256), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(view)
        for point, color in ((target, "lime"), (prediction, "yellow"),
                             (argmax_pixel[position], "cyan"),
                             (local_mean[position], "magenta")):
            x, y = point * 2
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=color, width=3)
        draw.text((8, 8), f"ep {index}  err {error_mm:.1f}mm", fill="white",
                  stroke_width=2, stroke_fill="black")
        sheet.paste(view, ((rank % 4) * 256, (rank // 4) * 256))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(rows, indent=2))
    print(json.dumps({mode: {
        "initial_mean_world_error_mm": float(np.mean([
            row["modes"][mode]["world_error_mm"] for row in rows])),
        "initial_median_world_error_mm": float(np.median([
            row["modes"][mode]["world_error_mm"] for row in rows]))}
        for mode in decoded}, indent=2), flush=True)


if __name__ == "__main__":
    main()
