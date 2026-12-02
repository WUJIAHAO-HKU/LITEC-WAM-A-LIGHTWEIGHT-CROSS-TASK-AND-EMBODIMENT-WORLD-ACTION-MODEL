#!/usr/bin/env python3
"""Audit source-balanced RLBench sampler mass without loading RGB features."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from sparseroute_wam.data.rlbench_eiwam import RLBenchEIWAMDataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--task", default=None)
    parser.add_argument("--sampling-mode", default="task-phase-source-balanced")
    parser.add_argument("--contextual-boost", type=float, default=1.0)
    parser.add_argument("--handoff-boost", type=float, default=1.0)
    parser.add_argument("--handoff-steps", type=int, default=8)
    parser.add_argument("--contextual-fraction", type=float, default=None)
    args = parser.parse_args()
    data = RLBenchEIWAMDataset.from_manifest(
        args.manifest, split="train", tasks=[args.task] if args.task else None,
    )
    weights = (
        data.sampling_weights(args.sampling_mode).numpy()
        if args.sampling_mode != "natural"
        else np.ones(len(data.windows))
    )
    mass: dict[str, float] = defaultdict(float)
    for window, weight in zip(data.windows, weights):
        episode = data.episodes[window.episode_index]
        if episode.episode_index >= 3000:
            weight *= args.contextual_boost
            if window.timestep < episode.min_training_timestep + args.handoff_steps:
                weight *= args.handoff_boost
        source = (
            "onpolicy_contextual" if episode.episode_index >= 3000
            else "onpolicy_legacy" if episode.episode_index >= 2000
            else "start_perturb" if episode.episode_index >= 1000
            else "original"
        )
        mass[f"{episode.task}/{source}"] += float(weight)
    if args.contextual_fraction is not None:
        if not 0 < args.contextual_fraction < 1:
            raise ValueError("contextual fraction must be between zero and one")
        contextual_mass = sum(
            value for key, value in mass.items() if key.endswith("/onpolicy_contextual")
        )
        other_mass = sum(mass.values()) - contextual_mass
        if contextual_mass <= 0 or other_mass <= 0:
            raise ValueError("both contextual and other sources are required")
        for key in mass:
            mass[key] *= (
                args.contextual_fraction / contextual_mass
                if key.endswith("/onpolicy_contextual")
                else (1.0 - args.contextual_fraction) / other_mass
            )
    total = float(sum(mass.values()))
    print(json.dumps({
        "windows": len(data.windows), "total_weight": total,
        "source_probability": {
            key: round(value / total, 6) for key, value in sorted(mass.items())
        },
    }, indent=2))


if __name__ == "__main__":
    main()
