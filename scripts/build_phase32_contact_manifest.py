#!/usr/bin/env python3
import copy
import hashlib
import json
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
BLOCKDATA = Path("/root/blockdata")
BASE = ROOT / "manifests/libero_four_suite_v1_phase_language.json"
DAGGER = ROOT / "manifests/phase19_dagger_round2.json"
OUTPUT = ROOT / "manifests/phase32_contact_breakthrough.json"
TARGET_INSTRUCTIONS = ROOT / "manifests/phase32_contact_breakthrough_instructions.json"
RETAINED_INSTRUCTIONS = ROOT / "manifests/phase32_phase18_retained_instructions.json"

TARGET_SUFFIXES = {
    "libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5",
    "libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5",
    "libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate_demo.hdf5",
    "libero_goal/put_the_bowl_on_top_of_the_cabinet_demo.hdf5",
    "libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5",
    "libero_goal/put_the_wine_bottle_on_the_rack_demo.hdf5",
}

TARGET_TEXT = [
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "put the bowl on top of the cabinet",
    "push the plate to the front of the stove",
    "put the wine bottle on the rack",
]


def matches(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return any(normalized.endswith(suffix) for suffix in TARGET_SUFFIXES)


def under_blockdata(path: str, dataset_root: str) -> str:
    absolute = (Path(dataset_root) / path).resolve()
    return absolute.relative_to(BLOCKDATA).as_posix()


base = json.loads(BASE.read_text(encoding="utf-8"))
dagger = json.loads(DAGGER.read_text(encoding="utf-8"))
payload = copy.deepcopy(base)
payload["dataset_root"] = str(BLOCKDATA)

rows = []
seen = set()
for source in (base, dagger):
    for row in source["demos"]:
        if not matches(row["relative_path"]):
            continue
        # Keep all official train/val demos and add only genuine DAgger train
        # demos. Duplicate demo identities at the same file are rejected.
        normalized = copy.deepcopy(row)
        normalized["relative_path"] = under_blockdata(
            row["relative_path"], source["dataset_root"]
        )
        key = (
            normalized["relative_path"],
            normalized["demo_name"],
            normalized["split"],
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(normalized)

payload["demos"] = sorted(
    rows,
    key=lambda row: (
        row["suite"], row["relative_path"], row["split"], row["demo_name"]
    ),
)
payload["files"] = []
for source in (base, dagger):
    for row in source.get("files", []):
        if not matches(row["relative_path"]):
            continue
        normalized = copy.deepcopy(row)
        normalized["relative_path"] = under_blockdata(
            row["relative_path"], source["dataset_root"]
        )
        if normalized not in payload["files"]:
            payload["files"].append(normalized)

payload["split_counts"] = {
    split: sum(1 for row in payload["demos"] if row["split"] == split)
    for split in ("train", "val", "test")
}
payload["suites"] = sorted({row["suite"] for row in payload["demos"]})
payload["content_sha256"] = ""
encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
TARGET_INSTRUCTIONS.write_text(
    json.dumps(TARGET_TEXT, indent=2) + "\n", encoding="utf-8"
)

old = json.loads(
    (ROOT / "manifests/phase18_dagger_adapter_instructions.json").read_text(
        encoding="utf-8"
    )
)
target_set = set(TARGET_TEXT)
# Keep the previous champion behavior for Goal-9 because neither new candidate
# improved it. The full and flow specialists own the other five instructions.
retained = [
    row for row in old
    if row not in target_set or row == "put the wine bottle on the rack"
]
RETAINED_INSTRUCTIONS.write_text(
    json.dumps(retained, indent=2) + "\n", encoding="utf-8"
)

train = [row for row in payload["demos"] if row["split"] == "train"]
val = [row for row in payload["demos"] if row["split"] == "val"]
assert train and val
assert {row["suite"] for row in train} == {"libero_spatial", "libero_goal"}
print(json.dumps({
    "manifest": str(OUTPUT),
    "train_demos": len(train),
    "val_demos": len(val),
    "target_instructions": len(TARGET_TEXT),
    "retained_phase18_instructions": len(retained),
}, sort_keys=True))
