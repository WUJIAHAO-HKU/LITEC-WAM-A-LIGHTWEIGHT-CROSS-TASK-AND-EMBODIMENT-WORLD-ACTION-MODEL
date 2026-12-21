#!/usr/bin/env python3
"""Split phase47 into weak-task recovery and strong-task replay manifests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SOURCE = ROOT / "manifests/phase47_five_task_balanced_phase_language.json"
WEAK = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
)
STRONG = (
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "pick_up_the_orange_juice_and_place_it_in_the_basket",
)


def write_subset(source: dict, tasks: tuple[str, ...], name: str) -> None:
    payload = dict(source)
    payload["experiment"] = f"phase48-{name}-v1"
    payload["task_filters"] = list(tasks)
    payload["demos"] = [
        row for row in source["demos"]
        if any(task in row["relative_path"] for task in tasks)
    ]
    paths = {row["relative_path"] for row in payload["demos"]}
    payload["files"] = [row for row in source["files"] if row["relative_path"] in paths]
    payload["suites"] = sorted({row["suite"] for row in payload["demos"]})
    payload["split_counts"] = {
        split: sum(row["split"] == split for row in payload["demos"])
        for split in ("train", "val", "test")
    }
    if name == "strong-replay":
        payload["phase_language_plans"] = {}
    payload.pop("content_sha256", None)
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(digest).hexdigest()
    output = ROOT / f"manifests/phase48_{name.replace('-', '_')}.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "counts": payload["split_counts"]}))


def main() -> None:
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    write_subset(source, WEAK, "weak-recovery")
    write_subset(source, STRONG, "strong-replay")


if __name__ == "__main__":
    main()

