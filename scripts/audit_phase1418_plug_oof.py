#!/usr/bin/env python3
"""Check whether Plug one-contact gains hold across optimization seeds."""

import sys

import numpy as np

sys.path.insert(0, "/root/blockdata/SparseRoute-WAM-Paper/scripts")
import train_phase1356_rlbench_plug_spatial_geometry as spatial


data = np.load(sys.argv[1])
seeds = data["seeds"]
contact = data["contact"]
target = data["target"]
scale = spatial.TRANSLATION_SCALE
baseline_error = np.linalg.norm(
    (data["baseline_prediction"][:, :3] - target[:, :3]) * scale, axis=1
) * 1000.0
candidate_error = np.linalg.norm(
    (data["prediction"][:, :3] - target[:, :3]) * scale, axis=1
) * 1000.0
rows = []
for seed in np.unique(seeds):
    mask = (seeds == seed) & (contact == 1)
    if not mask.any():
        continue
    old = float(baseline_error[mask].mean())
    new = float(candidate_error[mask].mean())
    rows.append((int(seed), int(mask.sum()), old, new))
    print(f"seed={seed} frames={mask.sum()} old_mm={old:.2f} new_mm={new:.2f}")
mask = contact == 1
print(
    f"SUMMARY one_contact_frames={mask.sum()} seeds={len(rows)} "
    f"improved_seeds={sum(new < old for _, _, old, new in rows)} "
    f"old_seed_macro_mm={np.mean([old for _, _, old, _ in rows]):.2f} "
    f"new_seed_macro_mm={np.mean([new for _, _, _, new in rows]):.2f} "
    f"old_mean_mm={baseline_error[mask].mean():.2f} "
    f"new_mean_mm={candidate_error[mask].mean():.2f} "
    f"old_p90_mm={np.percentile(baseline_error[mask], 90):.2f} "
    f"new_p90_mm={np.percentile(candidate_error[mask], 90):.2f}"
)
