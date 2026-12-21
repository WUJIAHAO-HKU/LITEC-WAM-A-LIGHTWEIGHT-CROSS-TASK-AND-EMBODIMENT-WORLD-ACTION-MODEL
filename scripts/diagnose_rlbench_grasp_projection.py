#!/usr/bin/env python3
"""Visual audit of train/selection grasp labels under the front camera.

Diagnostic only: no model training or deployment code; uses original demos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def project(world_xyz: np.ndarray, intrinsic: np.ndarray,
            camera_to_world: np.ndarray) -> np.ndarray:
    camera = np.linalg.solve(camera_to_world, np.r_[world_xyz, 1.0])[:3]
    homogeneous = intrinsic @ camera
    return homogeneous[:2] / homogeneous[2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--converted-root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", default=[0, 1, 64, 65, 70, 71])
    args = parser.parse_args()
    calibration = json.loads(args.calibration.read_text())
    intrinsic = np.asarray(calibration["front_camera_intrinsics"], np.float64)
    camera_to_world = np.asarray(calibration["front_camera_extrinsics"], np.float64)
    size = 320
    sheet = Image.new("RGB", (size * 3, size * 2), "white")
    trace_size = 256
    trace_sheet = Image.new("RGB", (trace_size * 5,
                                     trace_size * len(args.indices)), "white")
    wrist_sheet = Image.new("RGB", (trace_size * 5,
                                     trace_size * len(args.indices)), "white")
    report = []
    for rank, index in enumerate(args.indices):
        episode = args.converted_root / f"pick_and_lift__variation0__episode{index}"
        actions = np.load(episode / "actions.npy", mmap_mode="r")
        closes = np.flatnonzero(actions[:, 6] < 0.5)
        if not len(closes):
            continue
        close = int(closes[0])
        poses = np.load(episode / "ee_pose.npy", mmap_mode="r")
        grasp_xyz = poses[close, :3]
        rgb = Image.open(episode / "head_images" / "000000.png").convert("RGB")
        point = project(grasp_xyz, intrinsic, camera_to_world)
        drawn = rgb.resize((size, size), Image.Resampling.NEAREST)
        canvas = ImageDraw.Draw(drawn)
        x, y = point * size / rgb.width
        canvas.ellipse((x - 7, y - 7, x + 7, y + 7), outline="yellow", width=4)
        canvas.line((x - 12, y, x + 12, y), fill="yellow", width=2)
        canvas.line((x, y - 12, x, y + 12), fill="yellow", width=2)
        initial_point = project(poses[0, :3], intrinsic, camera_to_world)
        ix, iy = initial_point * size / rgb.width
        canvas.ellipse((ix - 6, iy - 6, ix + 6, iy + 6), outline="cyan", width=3)
        canvas.text((8, 8), f"episode {index}  close t={close}", fill="white",
                    stroke_width=2, stroke_fill="black")
        canvas.text((8, size - 28), f"projected: ({point[0]:.1f},{point[1]:.1f})",
                    fill="white", stroke_width=2, stroke_fill="black")
        sheet.paste(drawn, ((rank % 3) * size, (rank // 3) * size))
        report.append({"episode_index": index, "close_timestep": close,
                       "grasp_xyz": [float(v) for v in grasp_xyz],
                       "projected_pixel": [float(v) for v in point],
                       "projected_initial_ee_pixel": [float(v) for v in initial_point],
                       "image_size": rgb.size})
        trace_times = [0, max(0, close - 10), close,
                       min(close + 10, len(actions) - 1),
                       min(close + 30, len(actions) - 1)]
        for column, frame in enumerate(trace_times):
            trace = Image.open(episode / "head_images" /
                               f"{frame:06d}.png").convert("RGB")
            trace = trace.resize((trace_size, trace_size), Image.Resampling.NEAREST)
            draw_trace = ImageDraw.Draw(trace)
            draw_trace.text((8, 8),
                            f"ep {index} t={frame} grip={float(actions[frame, 6]):.2f}",
                            fill="white", stroke_width=2, stroke_fill="black")
            trace_sheet.paste(trace, (column * trace_size, rank * trace_size))
            wrist = Image.open(episode / "left_wrist_images" /
                               f"{frame:06d}.png").convert("RGB")
            wrist = wrist.resize((trace_size, trace_size), Image.Resampling.NEAREST)
            ImageDraw.Draw(wrist).text(
                (8, 8), f"ep {index} t={frame} grip={float(actions[frame, 6]):.2f}",
                fill="white", stroke_width=2, stroke_fill="black")
            wrist_sheet.paste(wrist, (column * trace_size, rank * trace_size))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    trace_sheet.save(args.output.with_name(args.output.stem + "_trace.png"))
    wrist_sheet.save(args.output.with_name(args.output.stem + "_wrist.png"))
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
