#!/usr/bin/env python3
"""Validate all persisted Phase128 train episodes and atomically finalize it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from collect_phase125_rlbench_rgbd import is_complete


TASKS = (
    "open_box",
    "open_microwave",
    "open_fridge",
    "pick_and_lift",
    "plug_charger_in_power_supply",
    "toilet_seat_up",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=64)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    if manifest.get("protocol") != "mt15_v1":
        raise ValueError("expected frozen mt15_v1 manifest")
    train_lower, train_upper = map(
        int, manifest["selection_policy"]["seed_ranges"]["train"]
    )
    if train_upper - train_lower + 1 < 90:
        raise ValueError("frozen train seed range is shorter than 90 episodes")

    counts: dict[str, int] = {}
    invalid: list[str] = []
    for task in TASKS:
        variation_dir = args.data_root / task / "variation0"
        expected = {f"episode{index}.npz" for index in range(90)}
        actual = {path.name for path in variation_dir.glob("episode*.npz")}
        extras = sorted(actual - expected)
        missing = sorted(expected - actual)
        if extras:
            invalid.append(f"{task}: unexpected files {extras}")
        if missing:
            invalid.append(f"{task}: missing files {missing}")
        valid = 0
        for index in range(90):
            path = variation_dir / f"episode{index}.npz"
            if is_complete(path, train_lower + index, args.image_size):
                valid += 1
            else:
                invalid.append(f"{task}: invalid episode{index}.npz")
        counts[task] = valid

    if invalid:
        raise RuntimeError("Phase128 validation failed:\n" + "\n".join(invalid))
    payload = {
        "schema": "sparseroute-wam.rlbench-phase128-rgbd-full90.v1",
        "source_split": "train",
        "validation_data_used": False,
        "test_data_used": False,
        "counts": counts,
        "episodes": sum(counts.values()),
        "complete": all(value == 90 for value in counts.values()),
        "validation": {
            "episode_indices": [0, 89],
            "seed_range": [train_lower, train_lower + 89],
            "image_size": args.image_size,
            "per_file_schema_checked": True,
        },
    }
    if not payload["complete"] or payload["episodes"] != 540:
        raise RuntimeError(f"Phase128 is incomplete: {payload}")
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.summary.with_suffix(args.summary.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.summary)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
