"""Audit grouped out-of-fold put-umbrella event predictions before control use."""

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    data = np.load(args.predictions)
    seeds = data["seeds"]
    steps = data["steps"]
    probability = data["phase_probability"]
    target = data["phase_target"][:, 2] > 0.5
    print(f"frames={len(seeds)} seeds={len(np.unique(seeds))} positives={target.sum()}")
    print("threshold grasp near streak TP FP FN precision recall false_seeds true_seeds first_correct first_wrong")
    for threshold in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        for grasp_threshold, near_threshold in ((0.0, 0.0), (0.7, 0.7), (0.9, 0.9)):
            instant = probability[:, 2] >= threshold
            if grasp_threshold:
                instant &= probability[:, 0] >= grasp_threshold
                instant &= probability[:, 1] >= near_threshold
            for streak_length in (1, 2, 3, 5):
                event = np.zeros(len(seeds), dtype=bool)
                for seed in np.unique(seeds):
                    ids = np.flatnonzero(seeds == seed)
                    ids = ids[np.argsort(steps[ids])]
                    streak = 0
                    previous_step = None
                    for index in ids:
                        if previous_step is not None and steps[index] - previous_step > 3:
                            streak = 0
                        streak = streak + 1 if instant[index] else 0
                        event[index] = streak >= streak_length
                        previous_step = steps[index]
                tp = int(np.sum(event & target))
                fp = int(np.sum(event & ~target))
                fn = int(np.sum(~event & target))
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                false_seeds = len(np.unique(seeds[event & ~target]))
                true_seeds = len(np.unique(seeds[event & target]))
                first_correct = 0
                first_wrong = 0
                for seed in np.unique(seeds):
                    ids = np.flatnonzero(seeds == seed)
                    ids = ids[np.argsort(steps[ids])]
                    hits = ids[event[ids]]
                    if len(hits):
                        if target[hits[0]]:
                            first_correct += 1
                        else:
                            first_wrong += 1
                print(
                    f"{threshold:.2f} {grasp_threshold:.1f} {near_threshold:.1f} "
                    f"{streak_length} {tp} {fp} {fn} {precision:.3f} "
                    f"{recall:.3f} {false_seeds} {true_seeds} "
                    f"{first_correct} {first_wrong}"
                )


if __name__ == "__main__":
    main()
