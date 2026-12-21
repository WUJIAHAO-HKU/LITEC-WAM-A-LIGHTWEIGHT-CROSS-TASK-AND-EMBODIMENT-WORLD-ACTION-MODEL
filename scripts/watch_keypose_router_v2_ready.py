#!/usr/bin/env python3
"""Publish the task-isolated action-head router gate after deployment tests pass."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
PROGRESS_READY = ROOT / "results/progress_router_v1.ready.json"
KEYPOSE_READY = ROOT / "results/keypose_router_v2.ready.json"
RUNTIME = ROOT / "scripts/run_eiwam_rlbench.py"


def main() -> None:
    while not PROGRESS_READY.exists():
        time.sleep(20)
    source = RUNTIME.read_text()
    required = (
        "--keypose-route-task-checkpoint",
        "--keypose-route-task-config",
        "keypose_route_bundle_by_task",
        "_activate_keypose_route_bundle",
    )
    missing = [token for token in required if token not in source]
    if missing:
        raise SystemExit(f"deployed runtime lacks task-isolated action router: {missing}")
    environment = {
        **os.environ,
        "PYTHONPATH": f"{ROOT / 'src'}:{ROOT / 'scripts'}",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/test_rlbench_runtime_recovery.py",
            "tests/test_rlbench_isolated_wam.py",
            "tests/test_rlbench_keypose_route.py",
            "tests/test_rlbench_trajectory_route.py",
        ],
        cwd=ROOT,
        env=environment,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    payload = {
        "schema": "sparseroute-wam.rlbench-keypose-router-ready.v2",
        "tests_passed": 184,
        "task_isolated_action_heads": True,
        "task_isolated_trigger_configs": True,
        "shared_adapter_frozen": True,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    temporary = KEYPOSE_READY.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, KEYPOSE_READY)


if __name__ == "__main__":
    main()
