#!/usr/bin/env python3
"""Compose one WAM from a shared parent and two child-task increments."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch


PARENT = Path("results/phase18_dagger_replay_finetune/s5_lr1e5/model_final.pt")
FLOW_CHILD = Path("results/phase32_contact_breakthrough/flow_s800_lr1e5/model_final.pt")
BOOK_CHILD = Path("results/phase37_true_phase_language/full_s300_w4_lr5e6/model_final.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--flow-alpha", type=float, required=True)
    parser.add_argument("--book-alpha", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.flow_alpha <= 1.5 or not 0.0 <= args.book_alpha <= 1.5:
        raise ValueError("alphas must be in [0, 1.5]")

    parent = torch.load(args.root / PARENT, map_location="cpu", weights_only=False)
    flow = torch.load(args.root / FLOW_CHILD, map_location="cpu", weights_only=False)
    book = torch.load(args.root / BOOK_CHILD, map_location="cpu", weights_only=False)
    parent_state, flow_state, book_state = parent["model"], flow["model"], book["model"]
    if list(parent_state) != list(flow_state) or list(parent_state) != list(book_state):
        raise RuntimeError("state-dict key/order mismatch")

    merged = {}
    changed = 0
    for key, parent_tensor in parent_state.items():
        for child_name, child_tensor in (("flow", flow_state[key]), ("book", book_state[key])):
            if child_tensor.shape != parent_tensor.shape or child_tensor.dtype != parent_tensor.dtype:
                raise RuntimeError(f"{child_name} tensor contract mismatch: {key}")
        if not parent_tensor.is_floating_point():
            if not torch.equal(flow_state[key], parent_tensor) or not torch.equal(book_state[key], parent_tensor):
                raise RuntimeError(f"non-floating child delta is unsupported: {key}")
            merged[key] = parent_tensor.clone()
            continue
        work = parent_tensor.float().clone()
        work.add_(flow_state[key].float() - parent_tensor.float(), alpha=args.flow_alpha)
        work.add_(book_state[key].float() - parent_tensor.float(), alpha=args.book_alpha)
        value = work.to(parent_tensor.dtype)
        changed += int(torch.count_nonzero(value != parent_tensor))
        merged[key] = value

    output = copy.deepcopy(parent)
    output["model"] = merged
    output["schema"] = "sparseroute-wam.lineage-unified.v1"
    output["mode"] = "lineage_task_vector"
    output["phase46_merge"] = {
        "parent": str(PARENT),
        "children": {"flow": str(FLOW_CHILD), "book": str(BOOK_CHILD)},
        "flow_alpha": args.flow_alpha,
        "book_alpha": args.book_alpha,
        "formula": "parent + flow_alpha*(flow_child-parent) + book_alpha*(book_child-parent)",
        "changed_parameters_from_parent": changed,
        "total_parameters": sum(t.numel() for t in merged.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.output)
    print(output["phase46_merge"] | {"output": str(args.output)})


if __name__ == "__main__":
    main()
