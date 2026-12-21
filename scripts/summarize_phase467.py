#!/usr/bin/env python3
"""Reuse the PutUmbrella train-heldout stage summarizer for Phase467."""

from pathlib import Path

import summarize_phase461 as base


base.ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase467_rlbench_put_body_route_trainheldout10"
)


if __name__ == "__main__":
    base.main()
