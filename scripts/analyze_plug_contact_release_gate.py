#!/usr/bin/env python3
"""Calibrate a train-only visual release gate for the RLBench Plug expert."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import train_phase1302_rlbench_plug_contact_servo as trainer  # noqa: E402


def percentile(values: np.ndarray, levels=(1, 5, 10, 25, 50, 75, 90, 95, 99)) -> dict[str, float]:
    values = np.asarray(values, np.float64)
    if values.size == 0:
        return {}
    return {f"p{level}": float(np.percentile(values, level)) for level in levels}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    loaded = trainer.load_data(args.data_root)
    front, wrist, state, motion, geometry, detected, episode, frames, episodes = loaded
    data = (front, wrist, state, motion, geometry, detected)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = trainer.PlugContactServo().cuda().eval()
    model.load_state_dict(checkpoint["state_dict"])
    ids = np.arange(len(front), dtype=np.int64)
    predicted_motion, predicted_geometry, logits = trainer.predict(model, data, ids)

    probability = 1.0 / (1.0 + np.exp(-logits))
    predicted_geometry_mm = np.linalg.norm(
        predicted_geometry[:, :3] * float(checkpoint["geometry_scale"]), axis=1
    ) * 1000.0
    true_geometry_mm = np.linalg.norm(
        geometry.numpy()[:, :3] * float(checkpoint["geometry_scale"]), axis=1
    ) * 1000.0
    true_both = detected.numpy().min(axis=1) >= 0.5
    predicted_both = probability.min(axis=1) >= 0.55
    near = frames <= 8
    terminal = frames <= 2
    predicted_geometry_vector_m = (
        predicted_geometry[:, :3] * float(checkpoint["geometry_scale"])
    )
    predicted_motion_translation_mm = np.linalg.norm(
        predicted_motion[:, :3] * float(checkpoint["translation_scale"]),
        axis=1,
    ) * 1000.0
    contact_geometry_prototype_m = np.median(
        predicted_geometry_vector_m[true_both], axis=0
    )
    prototype_error_mm = np.linalg.norm(
        predicted_geometry_vector_m - contact_geometry_prototype_m[None], axis=1
    ) * 1000.0

    rows = {}
    masks = {
        "all": np.ones(len(ids), dtype=bool),
        "true_both_contact": true_both,
        "predicted_both_contact": predicted_both,
        "near_release_8_frames": near,
        "terminal_2_frames": terminal,
        "true_both_and_terminal": true_both & terminal,
        "predicted_both_not_true": predicted_both & ~true_both,
    }
    for name, mask in masks.items():
        rows[name] = {
            "count": int(mask.sum()),
            "predicted_geometry_mm": percentile(predicted_geometry_mm[mask]),
            "true_geometry_mm": percentile(true_geometry_mm[mask]),
            "min_contact_probability": percentile(probability[mask].min(axis=1)),
            "predicted_contact_prototype_error_mm": percentile(
                prototype_error_mm[mask]
            ),
            "predicted_geometry_vector_median_m": (
                np.median(
                    predicted_geometry[mask, :3]
                    * float(checkpoint["geometry_scale"]), axis=0
                ).tolist()
                if mask.any() else []
            ),
            "true_geometry_vector_median_m": (
                np.median(
                    geometry.numpy()[mask, :3]
                    * float(checkpoint["geometry_scale"]), axis=0
                ).tolist()
                if mask.any() else []
            ),
        }

    candidates = []
    target = true_both & terminal
    for contact_threshold in (0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 0.95):
        for geometry_threshold_mm in (2, 3, 4, 5, 6, 8, 10, 12):
            prediction = (
                (probability.min(axis=1) >= contact_threshold)
                & (predicted_geometry_mm <= geometry_threshold_mm)
            )
            tp = int((prediction & target).sum())
            fp = int((prediction & ~target).sum())
            fn = int((~prediction & target).sum())
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            candidates.append({
                "contact_threshold": contact_threshold,
                "geometry_threshold_mm": geometry_threshold_mm,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })
    candidates.sort(key=lambda row: (row["f1"], row["precision"], row["recall"]), reverse=True)
    band_candidates = []
    target_contact = true_both
    for lower_mm in (8.0, 8.5, 9.0, 9.5, 10.0, 10.25, 10.5):
        for upper_mm in (10.5, 10.75, 11.0, 11.25, 11.5, 12.0, 13.0):
            if upper_mm <= lower_mm:
                continue
            prediction = (
                (probability.min(axis=1) >= 0.55)
                & (predicted_geometry_mm >= lower_mm)
                & (predicted_geometry_mm <= upper_mm)
            )
            tp = int((prediction & target_contact).sum())
            fp = int((prediction & ~target_contact).sum())
            fn = int((~prediction & target_contact).sum())
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-12)
            band_candidates.append({
                "lower_geometry_mm": lower_mm,
                "upper_geometry_mm": upper_mm,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            })
    band_candidates.sort(
        key=lambda row: (row["f1"], row["precision"], row["recall"]), reverse=True
    )
    # A consecutive-frame gate can miss a brief but decisive insertion event.
    # Calibrate a stricter single-frame bypass on train episodes only, and
    # report episode-level pre-contact false triggers (the deployment failure
    # mode that matters) in addition to frame-level precision/recall.
    high_confidence_candidates = []
    episode_ids = np.asarray(episode, dtype=np.int64)
    for contact_threshold in (0.90, 0.95, 0.97, 0.98, 0.99, 0.995):
        for prototype_threshold_mm in (5, 6, 7, 8, 9, 10, 12):
            prediction = (
                (probability.min(axis=1) >= contact_threshold)
                & (prototype_error_mm <= prototype_threshold_mm)
            )
            tp = int((prediction & true_both).sum())
            fp = int((prediction & ~true_both).sum())
            fn = int((~prediction & true_both).sum())
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            true_contact_episodes = 0
            detected_contact_episodes = 0
            false_trigger_episodes = 0
            for episode_id in np.unique(episode_ids):
                mask = episode_ids == episode_id
                if np.any(true_both[mask]):
                    true_contact_episodes += 1
                    detected_contact_episodes += int(
                        np.any(prediction[mask] & true_both[mask])
                    )
                false_trigger_episodes += int(
                    np.any(prediction[mask] & ~true_both[mask])
                )
            high_confidence_candidates.append({
                "contact_threshold": contact_threshold,
                "prototype_threshold_mm": prototype_threshold_mm,
                "frame_precision": precision,
                "frame_recall": recall,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "true_contact_episodes": true_contact_episodes,
                "detected_contact_episodes": detected_contact_episodes,
                "false_trigger_episodes": false_trigger_episodes,
            })
    high_confidence_candidates.sort(
        key=lambda row: (
            -row["false_trigger_episodes"],
            row["detected_contact_episodes"],
            row["frame_precision"],
            row["frame_recall"],
        ),
        reverse=True,
    )
    release_motion_candidates = []
    terminal_target = frames <= 2
    for contact_threshold in (0.55, 0.90, 0.95, 0.99):
        for motion_threshold_mm in (2, 3, 4, 5, 6, 8, 10, 12):
            prediction = (
                (probability.min(axis=1) >= contact_threshold)
                & (predicted_motion_translation_mm <= motion_threshold_mm)
            )
            tp = int((prediction & terminal_target).sum())
            fp = int((prediction & ~terminal_target).sum())
            fn = int((~prediction & terminal_target).sum())
            detected_terminal_episodes = 0
            early_trigger_episodes = 0
            for episode_id in np.unique(episode_ids):
                mask = episode_ids == episode_id
                detected_terminal_episodes += int(
                    np.any(prediction[mask] & terminal_target[mask])
                )
                early_trigger_episodes += int(
                    np.any(prediction[mask] & ~terminal_target[mask])
                )
            release_motion_candidates.append({
                "contact_threshold": contact_threshold,
                "motion_threshold_mm": motion_threshold_mm,
                "frame_precision": tp / max(tp + fp, 1),
                "frame_recall": tp / max(tp + fn, 1),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "detected_terminal_episodes": detected_terminal_episodes,
                "early_trigger_episodes": early_trigger_episodes,
            })
    report = {
        "schema": "sparseroute-wam.plug-release-gate-calibration.v1",
        "source": "RLBench train episodes 0-63, exact-replay-success subset only",
        "checkpoint": str(args.checkpoint),
        "sample_count": len(ids),
        "episode_count": int(episodes),
        "predicted_contact_geometry_prototype_m": (
            contact_geometry_prototype_m.tolist()
        ),
        "subsets": rows,
        "best_candidates": candidates[:20],
        "best_geometry_band_candidates": band_candidates[:20],
        "high_confidence_single_frame_candidates": high_confidence_candidates,
        "predicted_motion_translation_mm": {
            "all": percentile(predicted_motion_translation_mm),
            "true_both_contact": percentile(
                predicted_motion_translation_mm[true_both]
            ),
            "terminal_2_frames": percentile(
                predicted_motion_translation_mm[terminal_target]
            ),
        },
        "release_motion_candidates": release_motion_candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
