#!/usr/bin/env python3
"""Low-concurrency retry of UnplugCharger's sole infrastructure-invalid seed."""

from __future__ import annotations

import run_phase252_unplug_v3_trainheldout as base


base.OUT = base.ROOT / "results/phase392_rlbench_unplug_seed83_retry"
base.SEEDS = (730083,)
base.PARALLEL = 1
base.PORT_BASE = 19450
base.DISPLAY_BASE = 2580


if __name__ == "__main__":
    base.main()
