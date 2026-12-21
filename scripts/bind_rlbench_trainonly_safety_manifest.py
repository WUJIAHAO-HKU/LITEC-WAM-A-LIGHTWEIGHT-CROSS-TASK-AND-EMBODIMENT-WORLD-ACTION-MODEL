#!/usr/bin/env python3
"""Package unchanged EI-WAM weights with a train-only action-safety contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.adapter, map_location="cpu")
    old_manifest_path = Path(checkpoint["manifest"])
    original = json.loads(old_manifest_path.read_text())
    updated = json.loads(args.manifest.read_text())
    for key in ("tasks", "normalization", "state_representation",
                "persistent_initial_frame", "temporal_contract"):
        if original[key] != updated[key]:
            raise ValueError(f"safety manifest changed model input contract: {key}")
    old_safety = original["action_safety_contract"]
    new_safety = updated["action_safety_contract"]
    if (new_safety.get("source") != "original_train_split_plus_successful_trainonly_teacher_actions"
            or new_safety.get("official_validation_used") is not False
            or new_safety.get("sealed_test_used") is not False):
        raise ValueError("new safety manifest lacks clean train-only provenance")
    if np.any(np.asarray(new_safety["translation_abs_q999_xyz"]) <
              np.asarray(old_safety["translation_abs_q999_xyz"])):
        raise ValueError("safety limit was unexpectedly tightened")
    if new_safety["rotation_norm_q999"] < old_safety["rotation_norm_q999"]:
        raise ValueError("rotation limit was unexpectedly tightened")
    checkpoint["manifest"] = str(args.manifest.resolve())
    checkpoint["safety_manifest_upgrade"] = {
        "source_adapter": str(args.adapter.resolve()),
        "source_manifest": str(old_manifest_path.resolve()),
        "new_manifest": str(args.manifest.resolve()),
        "adapter_weights_changed": False,
        "official_validation_used": False,
        "sealed_test_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.save(checkpoint, args.output)
    print(json.dumps({"output": str(args.output), "adapter_weights_changed": False,
                      "translation_limit_xyz": new_safety["translation_abs_q999_xyz"],
                      "rotation_limit": new_safety["rotation_norm_q999"]}))


if __name__ == "__main__":
    main()
