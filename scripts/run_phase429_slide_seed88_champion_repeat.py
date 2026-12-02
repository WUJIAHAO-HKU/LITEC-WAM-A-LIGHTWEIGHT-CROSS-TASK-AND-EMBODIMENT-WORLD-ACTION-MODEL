#!/usr/bin/env python3
"""Independent strict repeat of the 9/10 SlideCabinet champion."""

from __future__ import annotations

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--rep", type=int, required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--display", type=int, required=True)
args = parser.parse_args()

import run_phase377_slide_sparse_rank2_chain_full10 as champion


champion.trial.base.OUT = (
    champion.trial.base.ROOT
    / f"results/phase429_rlbench_slide_seed88_champion_rep{args.rep}"
)
champion.trial.base.SEEDS = (730088,)
champion.trial.base.PARALLEL = 1
champion.trial.base.PORT_BASE = args.port
champion.trial.base.DISPLAY_BASE = args.display


if __name__ == "__main__":
    champion.trial.base.main()
