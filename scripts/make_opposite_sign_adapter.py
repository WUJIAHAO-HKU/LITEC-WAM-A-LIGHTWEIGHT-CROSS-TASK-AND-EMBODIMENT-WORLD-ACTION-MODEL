#!/usr/bin/env python3
"""Create a diagnostic opposite-endpoint variant of a train-only NPZ adapter."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as archive:
        payload = {name: archive[name] for name in archive.files}
    payload["sign_labels"] = -np.asarray(payload["sign_labels"])
    args.target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.target, **payload)
    print(args.target)


if __name__ == "__main__":
    main()
