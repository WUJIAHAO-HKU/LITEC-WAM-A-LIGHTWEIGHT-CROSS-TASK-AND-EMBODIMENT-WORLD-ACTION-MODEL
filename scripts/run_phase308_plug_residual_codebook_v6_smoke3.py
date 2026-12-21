#!/usr/bin/env python3
"""Smoke-test PlugCharger train-only residual codebook on seeds 80/84/87."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase294_plug_insertion_search_v3_full10 as v3  # noqa: E402


v3.base.OUT = ROOT / "results/phase308_rlbench_plug_residual_codebook_v6_smoke3"
v3.base.SEEDS = (730080, 730084, 730087)
v3.base.PARALLEL = 3
v3.base.PORT_BASE = 18740
v3.base.DISPLAY_BASE = 1880
_v3_policy_command = v3.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v3_policy_command(task, port)
    command += ["--trajectory-route-plug-residual-codebook-search"]
    return command


v3.base.policy_command = policy_command


if __name__ == "__main__":
    v3.base.main()
