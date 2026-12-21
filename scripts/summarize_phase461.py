#!/usr/bin/env python3
"""Summarize Phase461 train-heldout failure stages without simulator state."""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase461_rlbench_put_yaw_trainheldout10"
)


def match(pattern: str, text: str) -> str | None:
    value = re.search(pattern, text)
    return None if value is None else value.group(1)


def main() -> None:
    rows = []
    for seed in range(730080, 730090):
        matches = list((ROOT / "policy_logs").glob(
            f"batch*_put_umbrella_in_umbrella_stand_seed{seed}.log"
        ))
        if len(matches) != 1:
            raise RuntimeError(f"expected one policy log for seed {seed}: {matches}")
        log_path = matches[0]
        result_path = (
            ROOT / "trainheldout"
            / f"put_umbrella_in_umbrella_stand_seed{seed}"
            / "put_umbrella_in_umbrella_stand.json"
        )
        text = log_path.read_text(errors="replace")
        result = json.loads(result_path.read_text())["rollouts"][0]
        indices = [int(value) for value in re.findall(r"target_index=(\d+)", text)]
        rows.append({
            "seed": seed,
            "success": bool(result["success"]),
            "steps": int(result["steps"]),
            "episode": match(r"selected train-only episodic route.*episode=(episode\d+\.npz)", text),
            "yaw_rad": (
                None
                if (value := match(r"put visual grasp-yaw alignment active.*yaw=([-+0-9.eE]+)", text)) is None
                else float(value)
            ),
            "yaw_rejected": "put visual grasp-yaw alignment rejected" in text,
            "max_target_index": max(indices) if indices else None,
            "last_target_index": indices[-1] if indices else None,
            "release_authorized": "release authorized" in text,
            "direct_tip_active": "put direct tip alignment active" in text,
            "attachment_retry": "umbrella attachment retry" in text,
            "closed_lift_probe": "closed-lift probe armed" in text,
            "grasp_open_transitions": len(re.findall(r"gripper_now=0\.0 gripper_target=1\.0", text)),
        })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
