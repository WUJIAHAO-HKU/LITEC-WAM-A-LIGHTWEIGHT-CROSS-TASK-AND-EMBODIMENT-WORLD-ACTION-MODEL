from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_arx5_balanced_subset_manifest.py"
SCHEMA = "sparseroute-wam.robochallenge-arx5-manifest.v1"


def _episode(task: str, split: str, robot: str, index: int) -> dict:
    return {
        "task": task,
        "split": split,
        "robot_id": robot,
        "episode_name": f"episode_{index:06d}",
    }


def test_balanced_subset_preserves_canonical_manifest_schema(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    output = tmp_path / "fastlane.json"
    tasks = ["turn_on_the_light_switch", "wipe_the_table"]
    episodes = []
    for task in tasks:
        for split in ("train", "val"):
            for index in range(6):
                episodes.append(
                    _episode(task, split, f"rc_arx5_{3 + index % 3}", index)
                )
    source.write_text(
        json.dumps({"schema": SCHEMA, "tasks": tasks, "episodes": episodes}),
        encoding="utf-8",
    )

    subprocess.run(
        [
            sys.executable,
            str(BUILDER),
            "--input",
            str(source),
            "--output",
            str(output),
            "--train-per-task",
            "3",
            "--val-per-task",
            "3",
        ],
        check=True,
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema"] == SCHEMA
    assert payload["subset_contract"]["method"] == "per-task/per-robot episode-id-even"
    assert payload["counts"]["turn_on_the_light_switch"] == {
        "train": 6,
        "val": 6,
        "test": 0,
    }
    assert payload["counts"]["wipe_the_table"] == {
        "train": 3,
        "val": 3,
        "test": 0,
    }
