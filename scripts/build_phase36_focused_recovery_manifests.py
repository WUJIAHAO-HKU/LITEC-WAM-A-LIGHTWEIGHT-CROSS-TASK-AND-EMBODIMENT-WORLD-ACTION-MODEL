#!/usr/bin/env python3
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")

TASKS = {
    "spatial4": {
        "source": ROOT / "manifests/phase33_residual_contact.json",
        "suffix": "libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5",
        "instruction": "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    },
    "spatial7": {
        "source": ROOT / "manifests/phase32_contact_breakthrough.json",
        "suffix": "libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5",
        "instruction": "pick up the black bowl on the stove and place it on the plate",
    },
}


def finalize(payload: dict) -> dict:
    payload["demos"] = sorted(
        payload["demos"],
        key=lambda row: (
            row["suite"], row["relative_path"], row["split"], row["demo_name"]
        ),
    )
    payload["split_counts"] = {
        split: sum(row["split"] == split for row in payload["demos"])
        for split in ("train", "val", "test")
    }
    payload["suites"] = sorted({row["suite"] for row in payload["demos"]})
    payload["content_sha256"] = ""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


summary = {}
for name, config in TASKS.items():
    source = json.loads(config["source"].read_text(encoding="utf-8"))
    relevant = [
        copy.deepcopy(row)
        for row in source["demos"]
        if row["relative_path"].replace("\\", "/").endswith(config["suffix"])
    ]
    recovery_train = [
        row for row in relevant
        if row["split"] == "train" and bool(row.get("recovery_supervision"))
    ]
    official_train = [
        row for row in relevant
        if row["split"] == "train" and not bool(row.get("recovery_supervision"))
    ]
    validation = [row for row in relevant if row["split"] == "val"]
    tests = [row for row in relevant if row["split"] == "test"]
    if not recovery_train or not official_train or not validation:
        raise RuntimeError(f"incomplete focused dataset for {name}")

    matching_files = [
        copy.deepcopy(row)
        for row in source.get("files", [])
        if row["relative_path"].replace("\\", "/").endswith(config["suffix"])
    ]

    recovery_payload = copy.deepcopy(source)
    recovery_payload["demos"] = recovery_train + validation + tests
    recovery_payload["files"] = matching_files
    recovery_payload = finalize(recovery_payload)

    replay_payload = copy.deepcopy(source)
    replay_payload["demos"] = official_train + validation + tests
    replay_payload["files"] = matching_files
    replay_payload = finalize(replay_payload)

    recovery_path = ROOT / f"manifests/phase36_{name}_recovery.json"
    replay_path = ROOT / f"manifests/phase36_{name}_official_replay.json"
    instruction_path = ROOT / f"manifests/phase36_{name}_instruction.json"
    recovery_path.write_text(
        json.dumps(recovery_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    replay_path.write_text(
        json.dumps(replay_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    instruction_path.write_text(
        json.dumps([config["instruction"]], indent=2) + "\n",
        encoding="utf-8",
    )
    summary[name] = {
        "recovery_train_demos": len(recovery_train),
        "official_replay_train_demos": len(official_train),
        "validation_demos": len(validation),
        "test_demos": len(tests),
        "recovery_manifest": str(recovery_path),
        "replay_manifest": str(replay_path),
    }

print(json.dumps(summary, indent=2, sort_keys=True))
