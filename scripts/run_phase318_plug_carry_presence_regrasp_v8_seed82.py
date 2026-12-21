#!/usr/bin/env python3
"""Smoke-test evidence-gated PlugCharger v8 regrasp on train-heldout seed82."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path.insert(0, str(ROOT / "scripts"))

import run_phase294_plug_insertion_search_v3_full10 as v3  # noqa: E402


v3.base.OUT = ROOT / "results/phase318_rlbench_plug_carry_presence_regrasp_v8_seed82"
v3.base.SEEDS = (730082,)
v3.base.PARALLEL = 1
v3.base.PORT_BASE = 18850
v3.base.DISPLAY_BASE = 2000
_v3_policy_command = v3.policy_command


def policy_command(task: str, port: int) -> list[str]:
    command = _v3_policy_command(task, port)
    command += ["--trajectory-route-plug-carry-presence-regrasp"]
    return command


v3.base.policy_command = policy_command


if __name__ == "__main__":
    v3.base.main()
