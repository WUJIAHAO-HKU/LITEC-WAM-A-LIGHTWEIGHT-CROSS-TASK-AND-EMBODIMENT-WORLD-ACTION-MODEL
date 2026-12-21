#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np


root = Path("/root/blockdata1/eiwam_rlbench_results/phase1389_plug_axis_grid_train")
paths = sorted(root.glob("shard_*/episode_*.npz"))
states, axial, norms = [], [], []
episodes_with_samples = 0
for path in paths:
    with np.load(path, allow_pickle=False) as sample:
        if not len(sample["source_frame"]):
            continue
        episodes_with_samples += 1
        detected = np.asarray(sample["detected"], np.int64).sum(1)
        residual = np.asarray(sample["center_residual"], np.float32)
        axis = np.asarray(sample["insertion_axis"], np.float32)
        states.append(detected)
        axial.append(np.sum(residual * axis, axis=1) * 1000.0)
        norms.append(np.linalg.norm(residual, axis=1) * 1000.0)
states = np.concatenate(states) if states else np.empty(0, np.int64)
axial = np.concatenate(axial) if axial else np.empty(0, np.float32)
norms = np.concatenate(norms) if norms else np.empty(0, np.float32)
summary = {
    "episode_files": len(paths),
    "episodes_with_samples": episodes_with_samples,
    "samples": int(len(states)),
    "contact_state_counts": {
        str(i): int((states == i).sum()) for i in range(3)
    },
    "axial_residual_mm_p10_median_p90": (
        np.percentile(axial, [10, 50, 90]).round(4).tolist()
        if len(axial) else []
    ),
    "residual_norm_mm_p10_median_p90": (
        np.percentile(norms, [10, 50, 90]).round(4).tolist()
        if len(norms) else []
    ),
    "official_validation_used": False,
    "sealed_test_used": False,
}
print(json.dumps(summary, indent=2))
