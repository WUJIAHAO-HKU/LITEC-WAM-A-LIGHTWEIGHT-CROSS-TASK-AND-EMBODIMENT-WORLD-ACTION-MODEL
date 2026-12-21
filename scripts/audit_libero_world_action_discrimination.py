#!/usr/bin/env python3
"""Audit whether a frozen LIBERO world model distinguishes expert actions.

The audit never uses simulator success labels.  For each validation window it
compares the demonstrated action chunk with a cyclically mismatched chunk from
the same task.  Goal images are terminal frames from *training* demonstrations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.data.libero_hdf5 import task_name_from_path
from sparseroute_wam.models import SparseRouteWAM


def build_model(checkpoint_path: Path, device: torch.device) -> SparseRouteWAM:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = payload["model_config"]
    model = SparseRouteWAM(
        context_frames=int(cfg["context_frames"]),
        horizon=int(cfg["horizon"]),
        action_dim=int(cfg["action_dim"]),
        hidden=int(cfg["hidden"]),
        experts=int(cfg["experts"]),
        top_k=int(cfg["top_k"]),
        capacity_factor=float(cfg.get("capacity_factor", 3.0)),
        dispatch_mode=str(cfg.get("dispatch_mode", "dense_reference")),
        language_mode=str(cfg.get("language_mode", "hash")),
        language_vocab_size=cfg.get("language_vocab_size"),
        use_wrist=bool(cfg.get("use_wrist", False)),
        state_dim=int(cfg.get("state_dim", 9)),
        action_route_conditioning=bool(cfg.get("action_route_conditioning", False)),
        gripper_classifier=bool(cfg.get("gripper_classifier", False)),
        action_history_conditioning=bool(cfg.get("action_history_conditioning", False)),
    ).to(device)
    model.load_compatible_state_dict(payload["model"], strict=True)
    model.eval()
    return model


def resize_image(array: np.ndarray, device: torch.device) -> torch.Tensor:
    value = torch.from_numpy(np.asarray(array, dtype=np.uint8).copy()).permute(2, 0, 1)
    value = value.float().to(device) / 127.5 - 1.0
    return F.interpolate(value[None], (64, 64), mode="bilinear", align_corners=False)[0]


def load_train_goals(manifest_path: Path, device: torch.device, limit: int) -> dict[str, torch.Tensor]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = Path(payload["dataset_root"])
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in payload["demos"]:
        if row["split"] == "train":
            grouped.setdefault((row["relative_path"], task_name_from_path(Path(row["relative_path"]))), []).append(row["demo_name"])
    goals: dict[str, list[torch.Tensor]] = {}
    for (relative, task), demos in grouped.items():
        with h5py.File(root / relative, "r") as handle:
            chosen = demos if len(demos) <= limit else [demos[i] for i in np.linspace(0, len(demos) - 1, limit, dtype=int)]
            for demo in chosen:
                goals.setdefault(task, []).append(
                    resize_image(handle["data"][demo]["obs"]["agentview_rgb"][-1], device)
                )
    return {task: torch.stack(images) for task, images in goals.items()}


def per_example_frame_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(predicted, target, reduction="none").mean(dim=(1, 2, 3, 4))


def per_example_event_error(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=(1, 2))


def goal_distance(predicted: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
    # Last predicted frame against the nearest train-demo terminal frame.
    last = predicted[:, -1]
    distance = (last[:, None] - goals[None]).abs().mean(dim=(2, 3, 4))
    return distance.min(dim=1).values


def summarize(values: list[tuple[float, float]]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    margin = array[:, 1] - array[:, 0]
    return {
        "windows": int(len(array)),
        "expert_error": float(array[:, 0].mean()),
        "mismatched_error": float(array[:, 1].mean()),
        "wrong_minus_expert": float(margin.mean()),
        "expert_preference": float((margin > 0).mean()),
        "ties": float((margin == 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--windows-per-task", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--goal-images-per-task", type=int, default=20)
    args = parser.parse_args()
    device = torch.device("cuda")
    model = build_model(args.checkpoint, device)
    dataset = LiberoHDF5Dataset.from_manifest(
        args.manifest,
        split="val",
        context_frames=model.context_frames,
        horizon=model.action_flow.horizon,
        image_size=64,
        include_wrist=model.use_wrist,
    )
    goals = load_train_goals(args.manifest, device, args.goal_images_per_task)
    task_indices: dict[str, list[int]] = {}
    for index, window in enumerate(dataset.windows):
        task_indices.setdefault(dataset.tasks[window.file_index], []).append(index)

    metrics: dict[str, list[tuple[float, float]]] = {
        "future_frame": [], "terminal_goal": [], "events": [], "route_phase": []
    }
    per_task: dict[str, dict[str, dict[str, float]]] = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for task, indices in sorted(task_indices.items()):
            count = min(args.windows_per_task, len(indices))
            chosen = [indices[i] for i in np.linspace(0, len(indices) - 1, count, dtype=int)]
            local = {name: [] for name in metrics}
            for start in range(0, len(chosen), args.batch_size):
                subset = chosen[start : start + args.batch_size]
                if len(subset) < 2:
                    continue
                samples = [dataset[index] for index in subset]
                batch = {
                    key: torch.stack([sample[key] for sample in samples]).to(device)
                    for key in (
                        "context_rgb", "context_wrist", "robot_state", "future_rgb",
                        "future_actions", "events", "language_features", "language_tokens",
                        "language_mask", "phase_labels", "action_history",
                    )
                    if key in samples[0]
                }
                context = model.encode_context(
                    batch["context_rgb"], batch["robot_state"],
                    batch.get("language_features"), batch.get("language_tokens"),
                    batch.get("language_mask"), batch.get("context_wrist"),
                    batch.get("action_history"),
                )
                correct_action = batch["future_actions"]
                wrong_action = correct_action.roll(1, dims=0)
                correct = model.predict_world(context, correct_action)
                wrong = model.predict_world(context, wrong_action)
                pairs = {
                    "future_frame": (
                        per_example_frame_error(correct["future_rgb"], batch["future_rgb"]),
                        per_example_frame_error(wrong["future_rgb"], batch["future_rgb"]),
                    ),
                    "terminal_goal": (
                        goal_distance(correct["future_rgb"], goals[task]),
                        goal_distance(wrong["future_rgb"], goals[task]),
                    ),
                    "events": (
                        per_example_event_error(correct["event_logits"], batch["events"]),
                        per_example_event_error(wrong["event_logits"], batch["events"]),
                    ),
                    "route_phase": (
                        F.cross_entropy(correct["route_logits"].transpose(1, 2), batch["phase_labels"], reduction="none").mean(dim=1),
                        F.cross_entropy(wrong["route_logits"].transpose(1, 2), batch["phase_labels"], reduction="none").mean(dim=1),
                    ),
                }
                for name, (expert, mismatched) in pairs.items():
                    rows = list(zip(expert.float().cpu().tolist(), mismatched.float().cpu().tolist()))
                    metrics[name].extend(rows)
                    local[name].extend(rows)
            per_task[task] = {name: summarize(rows) for name, rows in local.items()}

    output = {
        "schema": "sparseroute-wam.libero-world-action-audit.v1",
        "protocol": {
            "split": "val", "success_labels_used": False,
            "negative": "cyclic action mismatch within task and batch",
            "goal_source": "terminal frames from train demonstrations",
            "windows_per_task_max": args.windows_per_task,
        },
        "aggregate": {name: summarize(rows) for name, rows in metrics.items()},
        "per_task": per_task,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output["aggregate"], indent=2))


if __name__ == "__main__":
    main()
