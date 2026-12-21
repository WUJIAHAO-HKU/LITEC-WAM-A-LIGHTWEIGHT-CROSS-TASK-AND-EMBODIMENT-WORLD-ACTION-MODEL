#!/usr/bin/env python3
"""Finalize the canonical full run for global screening without redundant evals."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


ROOT = Path("results/phase54_eiwam_arx5_all_tasks_firststep_s6000")


def main() -> None:
    required = [
        ROOT / "summary.json",
        ROOT / "adapter_best_firststep.pt",
        ROOT / "strict_val.json",
        ROOT / "strict_val_light_reference.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"canonical full artifacts are missing: {missing}")
    shutil.copy2(ROOT / "adapter_best_firststep.pt", ROOT / "adapter_selected.pt")
    payload = {
        "schema": "sparseroute-wam.ei-arx5-full-screening-bootstrap.v1",
        "selected": "fast_best_firststep",
        "selected_source": str((ROOT / "adapter_best_firststep.pt").resolve()),
        "selected_checkpoint": str((ROOT / "adapter_selected.pt").resolve()),
        "strict_evaluation": str((ROOT / "strict_val.json").resolve()),
        "selection_scope": "canonical bootstrap; global six-way screening is authoritative",
    }
    (ROOT / "strict_selection.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
