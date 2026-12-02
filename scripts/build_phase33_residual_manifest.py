#!/usr/bin/env python3
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
BLOCKDATA = Path("/root/blockdata")
SOURCE = ROOT / "manifests/phase32_contact_breakthrough.json"
CONTACT = ROOT / "manifests/phase19_dagger_round2_contact.json"
OUTPUT = ROOT / "manifests/phase33_residual_contact.json"
INSTRUCTIONS = ROOT / "manifests/phase33_residual_contact_instructions.json"

SUFFIXES = {
    "libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate_demo.hdf5",
    "libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5",
    "libero_goal/put_the_wine_bottle_on_the_rack_demo.hdf5",
}
TEXT = [
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "push the plate to the front of the stove",
    "put the wine bottle on the rack",
]


def matches(path: str) -> bool:
    path = path.replace("\\", "/")
    return any(path.endswith(suffix) for suffix in SUFFIXES)


payload = json.loads(SOURCE.read_text(encoding="utf-8"))
payload["demos"] = [row for row in payload["demos"] if matches(row["relative_path"])]
payload["files"] = [row for row in payload.get("files", []) if matches(row["relative_path"])]

contact = json.loads(CONTACT.read_text(encoding="utf-8"))
seen = {
    (row["relative_path"], row["demo_name"], row["split"])
    for row in payload["demos"]
}
for row in contact["demos"]:
    if row["split"] != "train" or not matches(row["relative_path"]):
        continue
    normalized = copy.deepcopy(row)
    absolute = (Path(contact["dataset_root"]) / row["relative_path"]).resolve()
    normalized["relative_path"] = absolute.relative_to(BLOCKDATA).as_posix()
    key = (normalized["relative_path"], normalized["demo_name"], normalized["split"])
    if key not in seen:
        payload["demos"].append(normalized)
        seen.add(key)

payload["demos"] = sorted(
    payload["demos"],
    key=lambda row: (row["suite"], row["relative_path"], row["split"], row["demo_name"]),
)
payload["split_counts"] = {
    split: sum(row["split"] == split for row in payload["demos"])
    for split in ("train", "val", "test")
}
payload["suites"] = sorted({row["suite"] for row in payload["demos"]})
payload["content_sha256"] = ""
payload["content_sha256"] = hashlib.sha256(
    json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
).hexdigest()
OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
INSTRUCTIONS.write_text(json.dumps(TEXT, indent=2) + "\n", encoding="utf-8")
print(json.dumps({"train": payload["split_counts"]["train"], "val": payload["split_counts"]["val"]}))
