#!/usr/bin/env python3
"""Low-rate, read-only frame capture for an active RoboChallenge robot."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import requests


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items() if key != "images"}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--worker-pid", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=3.0)
    args = parser.parse_args()

    token = os.environ.get("ROBOCHALLENGE_USER_TOKEN")
    if not token:
        raise SystemExit("ROBOCHALLENGE_USER_TOKEN is required")
    # A worker launched through a shell wrapper may retain harmless wrapper
    # text around the token; only the first non-whitespace field is the ID.
    token = token.strip().split()[0]
    args.output.mkdir(parents=True, exist_ok=True)
    url = f"http://api.robochallenge.cn/robots/{args.robot_id}/direct/state.pkl"
    params = [
        ("width", "224"),
        ("height", "224"),
        ("image_type", "cam_global"),
        ("image_type", "cam_arm"),
        ("image_type", "cam_side"),
        ("action_type", "leftjoint"),
    ]
    session = requests.Session()
    existing_sequences = []
    for path in args.output.glob("*_state.json"):
        try:
            existing_sequences.append(int(path.name.split("_", 1)[0]))
        except (ValueError, IndexError):
            continue
    sequence = max(existing_sequences, default=0)
    while Path(f"/proc/{args.worker_pid}").exists():
        started = time.monotonic()
        try:
            response = session.get(
                url,
                params=params,
                headers={"x-user-id": token},
                timeout=5,
            )
            response.raise_for_status()
            state = pickle.loads(response.content)
            images = state.get("images", {}) if isinstance(state, dict) else {}
            if images:
                sequence += 1
                stamp = time.strftime("%Y%m%d_%H%M%S")
                prefix = f"{sequence:06d}_{stamp}"
                for camera, encoded in sorted(images.items()):
                    if encoded is None:
                        continue
                    target = args.output / f"{prefix}_{camera}.png"
                    temporary = target.with_suffix(".png.part")
                    temporary.write_bytes(encoded)
                    temporary.replace(target)
                metadata = {
                    "run_id": args.run_id,
                    "capture_sequence": sequence,
                    "capture_unix_time": time.time(),
                    "robot_id": args.robot_id,
                    "state": jsonable(state),
                }
                target = args.output / f"{prefix}_state.json"
                temporary = target.with_suffix(".json.part")
                temporary.write_text(json.dumps(metadata) + "\n", encoding="utf-8")
                temporary.replace(target)
        except Exception as exc:
            print(f"capture warning: {type(exc).__name__}: {exc}", flush=True)
        elapsed = time.monotonic() - started
        time.sleep(max(0.2, args.interval - elapsed))


if __name__ == "__main__":
    main()
