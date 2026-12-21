#!/usr/bin/env python3
"""Independent strict baseline repeat for the sole PickAndLift failure seed."""

from __future__ import annotations

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--display", type=int, required=True)
args = parser.parse_args()

import run_phase245_champion6_trainheldout as base


base.OUT = base.ROOT / f"results/phase428_rlbench_pick_seed82_baseline_rep{args.rep}"
base.TASKS = ("pick_and_lift",)
base.SEEDS = (730082,)
base.PARALLEL = 1
base.PORT_BASE = args.port
base.DISPLAY_BASE = args.display


if __name__ == "__main__":
    base.main()
