#!/usr/bin/env python3
"""Reuse the PutUmbrella stage summarizer for Phase470."""

from pathlib import Path

import summarize_phase461 as base


base.ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase470_rlbench_put_carry_priority_body_route_trainheldout10"
)


if __name__ == "__main__":
    base.main()
