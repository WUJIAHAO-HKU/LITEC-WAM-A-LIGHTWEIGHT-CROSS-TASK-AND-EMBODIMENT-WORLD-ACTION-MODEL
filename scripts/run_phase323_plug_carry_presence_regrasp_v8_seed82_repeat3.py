#!/usr/bin/env python3
"""Run three independent Plug v8 seed82 train-heldout replicates."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")


def run_rep(rep: int) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_phase294_plug_insertion_search_v3_full10 as v3

    v3.base.OUT = (
        ROOT
        / f"results/phase323_rlbench_plug_carry_presence_regrasp_v8_seed82_repeat3/rep{rep}"
    )
    v3.base.SEEDS = (730082,)
    v3.base.PARALLEL = 1
    v3.base.PORT_BASE = 18880 + rep
    v3.base.DISPLAY_BASE = 2030 + rep
    insertion_policy_command = v3.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        command = insertion_policy_command(task, port)
        command += ["--trajectory-route-plug-carry-presence-regrasp"]
        return command

    v3.base.policy_command = policy_command
    v3.base.main()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rep", type=int)
    args = parser.parse_args()
    if args.rep is not None:
        run_rep(args.rep)
        return
    processes = [
        subprocess.Popen([sys.executable, __file__, "--rep", str(rep)])
        for rep in range(3)
    ]
    codes = [process.wait() for process in processes]
    if any(codes):
        raise SystemExit(f"Plug v8 seed82 replicates failed: {codes}")


if __name__ == "__main__":
    main()
