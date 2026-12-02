#!/usr/bin/env python3
"""Verify seed-disjoint, rare-event-balanced Put training CV assignments."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/blockdata/SparseRoute-WAM-Paper/scripts")
from train_phase1413_rlbench_put_rollout_endpoint import stratified_seed_folds


data = np.load(Path(sys.argv[1]))
seeds = data["seeds"]
detected = data["phase_target"][:, 2]
folds = stratified_seed_folds(seeds, detected)
assert len(folds) == 4
assert sorted(int(seed) for fold in folds for seed in fold) == sorted(
    int(seed) for seed in np.unique(seeds)
)
for index, fold in enumerate(folds):
    mask = np.isin(seeds, fold)
    print(
        f"fold={index} seeds={len(fold)} samples={int(mask.sum())} "
        f"detected_frames={int(detected[mask].sum())} "
        f"detected_seeds={int(sum(np.any(detected[seeds == seed]) for seed in fold))}"
    )
