#!/usr/bin/env python3
"""Locate fixed-seed composite runner for a train-only distillation pilot."""

import importlib
import json
from pathlib import Path


def main() -> None:
    for name in (
        "run_phase1082_rlbench_pick_factorized_endpoint_gate8",
        "run_phase1048_rlbench_slide_confirmed_release_gate",
    ):
        wrapper = importlib.import_module(name)
        runner = wrapper.runner
        value = {
            "wrapper": name,
            "runner_file": str(Path(runner.__file__).resolve()),
            "runner_name": runner.__name__,
            "tasks": list(getattr(runner, "TASKS", ())),
            "seeds": list(getattr(runner, "SEEDS", ())),
        }
        for field in ("OUT", "OUTPUT", "OUTPUT_DIR", "OUT_ROOT", "RESULT_DIR", "SUMMARY_SCHEMA"):
            if hasattr(runner, field):
                value[field] = str(getattr(runner, field))
        print(json.dumps(value))


if __name__ == "__main__":
    main()
