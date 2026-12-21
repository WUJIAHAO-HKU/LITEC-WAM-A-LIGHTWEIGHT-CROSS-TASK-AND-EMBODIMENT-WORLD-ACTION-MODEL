#!/usr/bin/env python3
"""Build a balanced five-task manifest for one unified WAM student."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
BASE_PATH = ROOT / "manifests/libero_four_suite_v1_phase_language.json"
PHASE_PATH = ROOT / "manifests/phase37_libero10_true_phase_language.json"
OUTPUT = ROOT / "manifests/phase47_five_task_balanced_phase_language.json"

TASKS = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "pick_up_the_cream_cheese_and_place_it_in_the_basket",
    "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy",
)
BOOK_LANGUAGE = "pick up the book and place it in the back compartment of the caddy"


def matches(row: dict, task: str) -> bool:
    return task in str(row.get("relative_path", ""))


def main() -> None:
    base = json.loads(BASE_PATH.read_text(encoding="utf-8"))
    phased = json.loads(PHASE_PATH.read_text(encoding="utf-8"))
    demos = []
    for task in TASKS:
        source = phased if task == TASKS[-1] else base
        rows = [row for row in source["demos"] if matches(row, task)]
        if sum(row["split"] == "train" for row in rows) != 40:
            raise RuntimeError(f"expected exactly 40 train demos for {task}")
        demos.extend(rows)

    selected_paths = {row["relative_path"] for row in demos}
    files = [row for row in base["files"] if row["relative_path"] in selected_paths]
    if len(files) != len(TASKS):
        raise RuntimeError(f"expected {len(TASKS)} unique files, got {len(files)}")

    payload = dict(base)
    # Keep the loader-supported manifest schema; phase47 identity belongs in
    # explicit metadata rather than overloading the schema discriminator.
    payload["schema"] = "sparseroute-wam.libero-manifest.v3"
    payload["experiment"] = "phase47-five-task-balanced-v1"
    payload["demos"] = demos
    payload["files"] = files
    payload["suites"] = sorted({row["suite"] for row in demos})
    payload["phase_contract"] = phased["phase_contract"]
    payload["action_stats"] = phased["action_stats"]
    payload["phase_language_plans"] = {
        BOOK_LANGUAGE: phased["phase_language_plans"][BOOK_LANGUAGE]
    }
    payload["task_filters"] = list(TASKS)
    counts = Counter(row["split"] for row in demos)
    payload["split_counts"] = dict(sorted(counts.items()))
    payload.pop("suite_filter", None)
    payload.pop("content_sha256", None)
    digest = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(digest).hexdigest()
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(OUTPUT), "split_counts": payload["split_counts"], "files": len(files)}))


if __name__ == "__main__":
    main()
