#!/usr/bin/env python3
"""Train-seed-only global action-tempo calibration pilot, not a benchmark score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner
original_command = aligned.policy_command


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--translation-gain", type=float, required=True)
    parser.add_argument("--port", type=int, default=50514)
    parser.add_argument("--display", type=int, default=9912)
    args = parser.parse_args()
    if not 0 < args.translation_gain <= 1:
        raise ValueError("global gain must be in (0,1]")
    if not args.adapter.is_file():
        raise FileNotFoundError(args.adapter)
    args.out.mkdir(parents=True, exist_ok=True)

    def calibrated_command(adapter: Path, port: int) -> list[str]:
        return original_command(adapter, port) + [
            "--translation-gain", str(args.translation_gain),
        ]

    runner.policy_command = calibrated_command
    task, seed = "reach_target", 730000
    runner.evaluate_batch(
        [(task, seed)], 0, args.adapter.resolve(), args.out.resolve(),
        args.port, args.display,
    )
    path = runner.result_path(args.out, task, seed)
    row = json.loads(path.read_text())["rollouts"][0]
    summary = {
        "schema": "sparseroute-wam.rlbench-global-gain-trainseed-pilot.v1",
        "task": task, "seed": seed, "success": bool(row["success"]),
        "steps": int(row["steps"]), "error": row["error"],
        "recovery_count": int(row["recovery_count"]),
        "action_diagnostics": row["action_diagnostics"],
        "translation_gain": args.translation_gain,
        "model_checkpoint_changed": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
