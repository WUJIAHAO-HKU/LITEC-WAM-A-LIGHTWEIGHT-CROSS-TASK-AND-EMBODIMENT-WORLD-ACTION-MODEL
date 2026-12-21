#!/usr/bin/env python3
"""Ten-seed grasp-directed RGB-D body-route evaluation."""

from __future__ import annotations

import run_phase467_put_body_route_trainheldout10 as base


runner = base.runner
runner.OUT = runner.ROOT / "results/phase469_rlbench_put_directed_body_route_trainheldout10"
runner.PORT_BASE = 20420
runner.DISPLAY_BASE = 3520


if __name__ == "__main__":
    runner.main()
