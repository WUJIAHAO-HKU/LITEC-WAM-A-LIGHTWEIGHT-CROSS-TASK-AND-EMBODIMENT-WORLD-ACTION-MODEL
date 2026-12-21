"""Build a compact diagnostic contact sheet from two RLBench rollout videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def frames(path: Path, steps: list[int]) -> tuple[list[np.ndarray], int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    values = []
    for step in steps:
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(step, total - 1))
        ok, image = capture.read()
        if not ok:
            raise ValueError(f"cannot decode frame {step} from {path}")
        values.append(cv2.resize(image, (256, 256), interpolation=cv2.INTER_CUBIC))
    capture.release()
    return values, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 10, 20, 30, 40, 50])
    args = parser.parse_args()
    rows = []
    for label, path in (("Highres baseline", args.baseline), ("Reach route", args.candidate)):
        images, count = frames(path, args.steps)
        row = np.full((290, 256 * len(images), 3), 255, dtype=np.uint8)
        for index, (step, image) in enumerate(zip(args.steps, images)):
            left = index * 256
            row[34:290, left:left + 256] = image
            cv2.putText(row, f"{label}: t={min(step, count - 1)}", (left + 8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 30, 40), 1, cv2.LINE_AA)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), np.vstack(rows)):
        raise RuntimeError(f"cannot write {args.out}")


if __name__ == "__main__":
    main()
