#!/usr/bin/env python3
"""Object-debug test of direct-tip XY at robust train release height."""

from __future__ import annotations

import run_phase451_put_direct_tip_shallow_object_debug_seed81 as base


debug = base.debug
debug.OUT = debug.ROOT / "results/phase452_rlbench_put_direct_tip_train_height_seed81"
debug.PORT_BASE = 20120
debug.DISPLAY_BASE = 3120


if __name__ == "__main__":
    debug.main()
