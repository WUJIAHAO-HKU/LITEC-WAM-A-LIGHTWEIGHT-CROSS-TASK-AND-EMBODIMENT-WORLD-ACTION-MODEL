#!/usr/bin/env python3
"""Create an evenly sampled video contact sheet for rollout diagnosis."""

from __future__ import annotations

import argparse
import math

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--columns", type=int, default=4)
    args = parser.parse_args()
    capture = cv2.VideoCapture(args.video)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise RuntimeError(f"video has no frames: {args.video}")
    indices = np.linspace(0, total - 1, args.frames, dtype=np.int64)
    frames = []
    for ordinal, index in enumerate(indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"failed to read frame {index}")
        cv2.putText(
            frame,
            f"{ordinal + 1}/{args.frames} frame={index}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        frames.append(frame)
    capture.release()
    height, width = frames[0].shape[:2]
    rows = math.ceil(len(frames) / args.columns)
    canvas = np.zeros((rows * height, args.columns * width, 3), dtype=np.uint8)
    for index, frame in enumerate(frames):
        row, column = divmod(index, args.columns)
        canvas[row * height : (row + 1) * height, column * width : (column + 1) * width] = frame
    if not cv2.imwrite(args.output, canvas):
        raise RuntimeError(f"failed to write contact sheet: {args.output}")


if __name__ == "__main__":
    main()
