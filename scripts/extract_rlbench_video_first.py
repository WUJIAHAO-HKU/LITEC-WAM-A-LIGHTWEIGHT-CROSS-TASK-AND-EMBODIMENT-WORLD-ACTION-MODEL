#!/usr/bin/env python3
"""Export the first rendered frame of a diagnostic rollout video."""

from __future__ import annotations

import argparse

import imageio.v2 as imageio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("image")
    args = parser.parse_args()
    reader = imageio.get_reader(args.video)
    frame = reader.get_data(0)
    reader.close()
    imageio.imwrite(args.image, frame)


if __name__ == "__main__":
    main()
