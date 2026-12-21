#!/usr/bin/env python3
"""Reuse the stage summarizer for Phase466."""

from pathlib import Path

import summarize_phase461 as base


base.ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase466_rlbench_put_body_yaw_trainheldout10"
)


if __name__ == "__main__":
    base.main()
