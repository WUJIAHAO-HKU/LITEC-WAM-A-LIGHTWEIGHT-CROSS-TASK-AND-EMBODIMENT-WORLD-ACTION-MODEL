#!/usr/bin/env python3
"""Offline gate for WAM candidate ranking before closed-loop deployment."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.models.candidate_ranking import (
    WorldCandidateRanker,
    score_action_candidates,
    score_with_ranker,
)


def move_batch(raw: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in raw.items()
    }


def build_model(checkpoint: dict, device: torch.device) -> SparseRouteWAM:
    config = checkpoint["model_config"]
    model = SparseRouteWAM(
        context_frames=int(config["context_frames"]),
        horizon=int(config["horizon"]),
        action_dim=int(config["action_dim"]),
        hidden=int(config["hidden"]),
        experts=int(config["experts"]),
        top_k=int(config["top_k"]),
        capacity_factor=float(config.get("capacity_factor", 3.0)),
        dispatch_mode=str(config.get("dispatch_mode", "dense_reference")),
        language_mode=str(config.get("language_mode", "hash")),
        language_vocab_size=config.get("language_vocab_size"),
        use_wrist=bool(config.get("use_wrist", False)),
        state_dim=int(config.get("state_dim", 9)),
        action_route_conditioning=bool(
            config.get("action_route_conditioning", False)
        ),
        gripper_classifier=bool(config.get("gripper_classifier", False)),
        action_history_conditioning=bool(
            config.get("action_history_conditioning", False)
        ),
    ).to(device)
    incompatible = model.load_compatible_state_dict(checkpoint["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError("checkpoint strict load failed")
    model.eval()
    return model


def encode(model: SparseRouteWAM, batch: dict) -> torch.Tensor:
    return model.encode_context(
        batch["context_rgb"],
        batch["robot_state"],
        batch.get("language_features"),
        batch.get("language_tokens"),
        batch.get("language_mask"),
        batch.get("context_wrist") if model.use_wrist else None,
        batch.get("action_history"),
    )


def candidate_error(candidates: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    continuous = candidates[..., :6].sub(target[:, None, ..., :6]).abs().mean(
        dim=(-1, -2)
    )
    gripper = (
        (candidates[..., 6] > 0)
        != (target[:, None, ..., 6] > 0)
    ).float().mean(dim=-1)
    return continuous + 0.25 * gripper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ranker-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-windows", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260830)
    args = parser.parse_args()
    if min(args.max_windows, args.batch_size, args.candidates, args.flow_steps) < 1:
        raise ValueError("all evaluation sizes must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset = LiberoHDF5Dataset.from_manifest(
        args.manifest, split=args.split, stride=4
    )
    count = min(args.max_windows, len(dataset))
    indices = sorted(
        np.random.default_rng(args.seed).choice(
            len(dataset), size=count, replace=False
        ).tolist()
    )
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(checkpoint, device)
    ranker = None
    if args.ranker_checkpoint is not None:
        ranker_payload = torch.load(
            args.ranker_checkpoint, map_location="cpu", weights_only=False
        )
        ranker = WorldCandidateRanker(
            int(model.step_embedding.shape[-1]), model.horizon
        ).to(device)
        incompatible = ranker.load_state_dict(ranker_payload["ranker"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError("ranker strict load failed")
        ranker.eval()

    sums: Counter[str] = Counter()
    suite_sums: dict[str, Counter[str]] = defaultdict(Counter)
    rows = 0
    selection_counts: Counter[int] = Counter()
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.inference_mode(), torch.random.fork_rng(devices=devices):
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        for raw in loader:
            batch = move_batch(raw, device)
            context = encode(model, batch)
            trajectories = [
                model.action_flow.sample(
                    model.action_context(context), steps=args.flow_steps
                )
                for _ in range(args.candidates)
            ]
            candidates = torch.stack(trajectories, dim=1)
            target = batch["future_actions"]
            error = candidate_error(candidates, target)
            if ranker is None:
                score, components = score_action_candidates(model, context, candidates)
            else:
                score = score_with_ranker(model, ranker, context, candidates)
                components = {}
            selected_index = score.argmax(dim=1)
            oracle_index = error.argmin(dim=1)
            row_index = torch.arange(target.shape[0], device=device)
            selected = candidates[row_index, selected_index]
            oracle = candidates[row_index, oracle_index]
            mean_three = candidates[:, : min(3, args.candidates)].mean(dim=1)
            mean_all = candidates.mean(dim=1)
            score_weights = score.softmax(dim=1)
            weighted = (
                candidates * score_weights[..., None, None]
            ).sum(dim=1)

            # Counterfactual gate: the demonstrated action must outrank simple
            # corruptions often enough to justify online use of this score.
            zero = torch.zeros_like(target)
            reverse = -target
            reverse[..., 6] = target[..., 6]
            delay = torch.cat((torch.zeros_like(target[:, :1]), target[:, :-1]), dim=1)
            shuffled = target.flip(1)
            contrast = torch.stack((target, zero, reverse, delay, shuffled), dim=1)
            contrast_score = (
                score_with_ranker(model, ranker, context, contrast)
                if ranker is not None
                else score_action_candidates(model, context, contrast)[0]
            )
            contrast_rank = contrast_score.argsort(dim=1, descending=True)
            expert_rank = (contrast_rank == 0).nonzero(as_tuple=False)[:, 1]

            metrics = {
                "selected_error": candidate_error(selected[:, None], target).squeeze(1),
                "oracle_error": candidate_error(oracle[:, None], target).squeeze(1),
                "mean3_error": candidate_error(mean_three[:, None], target).squeeze(1),
                "mean_all_error": candidate_error(mean_all[:, None], target).squeeze(1),
                "weighted_error": candidate_error(weighted[:, None], target).squeeze(1),
                "random_error": error[:, 0],
                "selected_is_oracle": (selected_index == oracle_index).float(),
                "selected_oracle_regret": error[row_index, selected_index]
                - error[row_index, oracle_index],
                "expert_counterfactual_top1": (expert_rank == 0).float(),
                "expert_counterfactual_rank": expert_rank.float(),
                "candidate_score_span": score.amax(dim=1) - score.amin(dim=1),
                "candidate_error_span": error.amax(dim=1) - error.amin(dim=1),
                "weight_entropy": -(
                    score_weights * score_weights.clamp_min(1e-8).log()
                ).sum(dim=1),
            }
            instructions = raw["instruction"]
            for local_index, instruction in enumerate(instructions):
                suite = "libero_10" if "SCENE" in raw["source_file"][local_index] else (
                    "libero_spatial" if "libero_spatial" in raw["source_file"][local_index]
                    else "libero_object" if "libero_object" in raw["source_file"][local_index]
                    else "libero_goal"
                )
                for name, values in metrics.items():
                    value = float(values[local_index])
                    sums[name] += value
                    suite_sums[suite][name] += value
                suite_sums[suite]["rows"] += 1
                selection_counts[int(selected_index[local_index])] += 1
                rows += 1
            for name, values in components.items():
                sums[f"component_{name}_mean"] += float(values.mean()) * target.shape[0]

    result = {
        "schema": "sparseroute-wam.world-candidate-ranking.v1",
        "checkpoint": str(args.checkpoint.resolve()),
        "ranker_checkpoint": (
            None
            if args.ranker_checkpoint is None
            else str(args.ranker_checkpoint.resolve())
        ),
        "manifest": str(args.manifest.resolve()),
        "split": args.split,
        "windows": rows,
        "candidates": args.candidates,
        "flow_steps": args.flow_steps,
        "seed": args.seed,
        "metrics": {key: value / rows for key, value in sorted(sums.items())},
        "suite_metrics": {
            suite: {
                key: value / values["rows"]
                for key, value in sorted(values.items())
                if key != "rows"
            }
            for suite, values in sorted(suite_sums.items())
        },
        "selection_counts": {
            str(key): value for key, value in sorted(selection_counts.items())
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
