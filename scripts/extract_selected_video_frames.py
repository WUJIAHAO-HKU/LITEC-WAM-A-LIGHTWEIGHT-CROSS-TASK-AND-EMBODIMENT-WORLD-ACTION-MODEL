#!/usr/bin/env python3
"""Extract exact native-resolution frames from an authentic rollout video."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--indices", nargs="+", type=int, required=True)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.input))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1 or any(index < 0 or index >= total for index in args.indices):
        raise ValueError(f"frame index outside video length {total}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in args.indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        valid, frame = capture.read()
        if not valid:
            raise OSError(f"could not decode frame {index}")
        encoded, image = cv2.imencode(".png", frame)
        if not encoded:
            raise OSError(f"could not encode frame {index}")
        output = args.output_dir / f"frame{index:04d}_native.png"
        image.tofile(str(output))
        print(f"{index}: {frame.shape[1]}x{frame.shape[0]} {output}")
    capture.release()


if __name__ == "__main__":
    main()
