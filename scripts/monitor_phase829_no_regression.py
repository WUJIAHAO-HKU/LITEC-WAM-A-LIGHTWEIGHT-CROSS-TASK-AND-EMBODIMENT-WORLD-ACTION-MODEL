#!/usr/bin/env python3
"""Fail-fast watchdog for the phase829 matched-fingerprint MT15 regression."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import time


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CHAMPION = ROOT / "results/phase815_rlbench_strict_composite_v23_closemicrowave_top5"
CANDIDATE = ROOT / "results/phase829_rlbench_strict_composite_v26_taskisolated"


def rollout(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["rollouts"][0]


def descendants(parent: int) -> list[int]:
    relations: dict[int, list[int]] = {}
    for item in Path("/proc").iterdir():
        if not item.name.isdigit():
            continue
        try:
            fields = (item / "stat").read_text().split()
            relations.setdefault(int(fields[3]), []).append(int(item.name))
        except (FileNotFoundError, PermissionError, IndexError, ValueError):
            pass
    found: list[int] = []
    stack = list(relations.get(parent, ()))
    while stack:
        pid = stack.pop()
        found.append(pid)
        stack.extend(relations.get(pid, ()))
    return found


def terminate_tree(parent: int) -> None:
    targets = descendants(parent) + [parent]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in targets:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            time.sleep(3)


def audit() -> tuple[list[dict], list[dict]]:
    checked: list[dict] = []
    violations: list[dict] = []
    for candidate_path in sorted((CANDIDATE / "closed_loop_gate").glob("*/*.json")):
        try:
            current = rollout(candidate_path)
        except (json.JSONDecodeError, KeyError):
            continue
        task = current["task"]
        seed = int(current["seed"])
        champion_path = (
            CHAMPION / "closed_loop_gate" / f"{task}_seed{seed}" / f"{task}.json"
        )
        if not champion_path.is_file():
            continue
        reference = rollout(champion_path)
        fingerprints_match = (
            current.get("initial_observation_fingerprint")
            == reference.get("initial_observation_fingerprint")
        )
        record = {
            "task": task,
            "seed": seed,
            "champion_success": bool(reference["success"]),
            "candidate_success": bool(current["success"]),
            "fingerprints_match": fingerprints_match,
        }
        checked.append(record)
        if not fingerprints_match or (
            record["champion_success"] and not record["candidate_success"]
        ):
            violations.append(record)
    return checked, violations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument(
        "--allow-existing-violation",
        action="append",
        default=[],
        metavar="TASK:SEED",
        help="Preserve an already-recorded failure while guarding new rollouts.",
    )
    args = parser.parse_args()
    allowed: set[tuple[str, int]] = set()
    for value in args.allow_existing_violation:
        task, separator, seed = value.rpartition(":")
        if not separator or not task:
            parser.error(f"invalid allowed violation: {value!r}")
        allowed.add((task, int(seed)))
    report = CANDIDATE / "no_regression_watchdog.json"
    while True:
        checked, violations = audit()
        allowed_violations = [
            row for row in violations if (row["task"], row["seed"]) in allowed
        ]
        new_violations = [
            row for row in violations if (row["task"], row["seed"]) not in allowed
        ]
        payload = {
            "schema": "sparseroute-wam.phase829-no-regression-watchdog.v1",
            "runner_pid": args.runner_pid,
            "checked_rollouts": len(checked),
            "allowed_existing_violations": allowed_violations,
            "violations": new_violations,
            "status": "failed" if new_violations else "running",
        }
        if new_violations:
            report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            terminate_tree(args.runner_pid)
            return
        if (CANDIDATE / "summary.json").is_file():
            payload["status"] = "passed"
            report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return
        try:
            os.kill(args.runner_pid, 0)
        except ProcessLookupError:
            payload["status"] = "runner_missing"
            report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return
        report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
