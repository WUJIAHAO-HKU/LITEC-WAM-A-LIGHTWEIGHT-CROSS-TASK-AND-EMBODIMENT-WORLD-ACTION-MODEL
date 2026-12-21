#!/usr/bin/env python3
"""Train a compact preference head over frozen WAM dynamics features."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from evaluate_world_candidate_ranking import (
    build_model,
    candidate_error,
    encode,
    move_batch,
)
from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models.candidate_ranking import (
    WorldCandidateRanker,
    score_with_ranker,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def corruptions(target: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(target)
    reverse = -target
    reverse[..., 6] = target[..., 6]
    delay = torch.cat((torch.zeros_like(target[:, :1]), target[:, :-1]), dim=1)
    shuffled = target.flip(1)
    gripper_flip = target.clone()
    gripper_flip[..., 6] = -gripper_flip[..., 6]
    return torch.stack((target, zero, reverse, delay, shuffled, gripper_flip), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--flow-steps", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.candidates, args.flow_steps) < 1:
        raise ValueError("training sizes must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = LiberoHDF5Dataset.from_manifest(
        args.manifest, split="train", stride=4
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        generator=generator,
        persistent_workers=args.num_workers > 0,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    hidden = int(model.step_embedding.shape[-1])
    ranker = WorldCandidateRanker(hidden, model.horizon).to(device)
    optimizer = torch.optim.AdamW(
        ranker.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )

    started = time.perf_counter()
    iterator = iter(loader)
    history = []
    for step in range(args.steps):
        try:
            raw = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            raw = next(iterator)
        batch = move_batch(raw, device)
        with torch.no_grad():
            context = encode(model, batch)
            routed = model.action_context(context)
            candidates = torch.stack(
                [
                    model.action_flow.sample(routed, steps=args.flow_steps)
                    for _ in range(args.candidates)
                ],
                dim=1,
            )
            errors = candidate_error(candidates, batch["future_actions"])
            best_index = errors.argmin(dim=1)
        candidate_scores = score_with_ranker(model, ranker, context, candidates)
        target_weights = (-errors / 0.10).softmax(dim=1)
        listwise = F.kl_div(
            candidate_scores.log_softmax(dim=1),
            target_weights,
            reduction="batchmean",
        )
        predicted_weights = candidate_scores.softmax(dim=1)
        weighted_action = (
            candidates * predicted_weights[..., None, None]
        ).sum(dim=1)
        aggregate_continuous = F.smooth_l1_loss(
            weighted_action[..., :6], batch["future_actions"][..., :6]
        )
        aggregate_gripper = F.binary_cross_entropy_with_logits(
            weighted_action[..., 6],
            (batch["future_actions"][..., 6] > 0).to(weighted_action.dtype),
        )
        aggregate = aggregate_continuous + 0.25 * aggregate_gripper

        contrast = corruptions(batch["future_actions"])
        contrast_scores = score_with_ranker(model, ranker, context, contrast)
        contrastive = F.cross_entropy(
            contrast_scores,
            torch.zeros(context.shape[0], dtype=torch.long, device=device),
        )
        loss = aggregate + 0.25 * listwise + 0.25 * contrastive
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(ranker.parameters(), 5.0)
        optimizer.step()

        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            with torch.no_grad():
                selected = candidate_scores.argmax(dim=1)
                contrast_top1 = (contrast_scores.argmax(dim=1) == 0).float().mean()
                row = {
                    "step": step + 1,
                    "loss": float(loss),
                    "listwise": float(listwise),
                    "contrastive": float(contrastive),
                    "aggregate": float(aggregate),
                    "candidate_best_top1": float((selected == best_index).float().mean()),
                    "expert_contrast_top1": float(contrast_top1),
                    "grad_norm": float(grad_norm),
                }
                history.append(row)
                print(json.dumps(row), flush=True)

    base_sha256 = file_sha256(args.checkpoint.resolve())
    payload = {
        "schema": "sparseroute-wam.world-candidate-ranker.v1",
        "ranker": ranker.state_dict(),
        "ranker_config": {"hidden": hidden, "horizon": model.horizon},
        "base_checkpoint": str(args.checkpoint.resolve()),
        "base_checkpoint_sha256": base_sha256,
        "manifest": str(args.manifest.resolve()),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "candidates": args.candidates,
        "flow_steps": args.flow_steps,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "wall_seconds": time.perf_counter() - started,
        "history": history,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    summary = dict(payload)
    summary.pop("ranker")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
