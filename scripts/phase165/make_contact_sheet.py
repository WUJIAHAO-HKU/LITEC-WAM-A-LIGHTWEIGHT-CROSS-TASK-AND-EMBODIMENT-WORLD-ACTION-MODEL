#!/usr/bin/env python3
"""Render uniformly sampled diagnostic frames from RLBench rollout videos."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    source = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    capture = cv2.VideoCapture(str(source))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    end = int(sys.argv[4]) if len(sys.argv) > 4 else max(0, count - 1)
    sample_count = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    frames = []
    for index in np.linspace(start, min(end, max(0, count - 1)), sample_count).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        frame = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.putText(
            frame,
            f"frame {index}/{count}",
            (7, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        frames.append(frame)
    capture.release()
    while len(frames) % 4:
        frames.append(np.zeros_like(frames[0]))
    sheet = cv2.vconcat(
        [cv2.hconcat(frames[index : index + 4]) for index in range(0, len(frames), 4)]
    )
    if not cv2.imwrite(str(destination), sheet):
        raise RuntimeError(f"failed to write {destination}")


if __name__ == "__main__":
    main()
