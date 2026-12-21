#!/usr/bin/env python3
"""Run three independent fixed-seed PutUmbrella v24 train-heldout replicates."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")


def run_rep(rep: int) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_phase295_put_umbrella_v13_object_debug_seed80 as put

    put.base.OUT = (
        ROOT
        / f"results/phase317_rlbench_put_umbrella_v24_feature_tracking_repeat3/rep{rep}"
    )
    put.base.PORT_BASE = 18840 + rep
    put.base.DISPLAY_BASE = 1990 + rep
    v13_policy_command = put.policy_command

    def policy_command(task: str, port: int) -> list[str]:
        command = v13_policy_command(task, port)
        command += [
            "--trajectory-route-put-release-visual-height-only",
            "--trajectory-route-put-online-tip-servo",
        ]
        return command

    put.base.policy_command = policy_command
    put.base.main()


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
        raise SystemExit(f"PutUmbrella v24 replicates failed: {codes}")


if __name__ == "__main__":
    main()
