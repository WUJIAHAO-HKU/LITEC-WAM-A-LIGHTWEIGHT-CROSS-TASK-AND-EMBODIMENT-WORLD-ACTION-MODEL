#!/usr/bin/env python3
"""Small real-data forward/backward test with a hard 50GiB CUDA cap."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sparseroute_wam.data import LiberoHDF5Dataset
from sparseroute_wam.models import SparseRouteWAM
from sparseroute_wam.utils import GPUMemoryGuard


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--max-windows", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--memory-cap-gib", type=float, default=50.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    files = sorted((args.dataset_root / args.suite).glob("*.hdf5"))[: args.max_files]
    dataset = LiberoHDF5Dataset(files, max_windows=args.max_windows)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    guard = GPUMemoryGuard(cap_gib=args.memory_cap_gib, warning_gib=min(48.0, args.memory_cap_gib - 1))
    guard.configure()
    model = SparseRouteWAM(
        hidden=args.hidden,
        experts=args.experts,
        top_k=args.top_k,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    memory = [guard.check("initialized")]
    losses: list[dict[str, float]] = []
    started = time.time()

    for step, raw in enumerate(loader):
        if step >= args.steps:
            break
        batch = {
            key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in raw.items()
        }
        optimizer.zero_grad(set_to_none=True)
        autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast(device_type="cpu", enabled=False)
        with autocast:
            output = model(batch)
            frame_loss = F.l1_loss(output["future_rgb"], batch["future_rgb"])
            event_loss = F.binary_cross_entropy_with_logits(output["event_logits"], batch["events"])
            flow_loss = output["action_flow_loss"]
            route_loss = output["route_balance"]
            loss = frame_loss + flow_loss + 0.1 * event_loss + 0.01 * route_loss
        loss.backward()
        optimizer.step()
        losses.append({
            "step": step,
            "total": float(loss.detach()),
            "frame": float(frame_loss.detach()),
            "action_flow": float(flow_loss.detach()),
            "events": float(event_loss.detach()),
            "route": float(route_loss.detach()),
        })
        memory.append(guard.check(f"step_{step}"))

    result = {
        "schema": "sparseroute-wam.smoke.v1",
        "passed": len(losses) == args.steps and all(torch.isfinite(torch.tensor(row["total"])) for row in losses),
        "device": str(device),
        "suite": args.suite,
        "files": [str(path.resolve()) for path in files],
        "dataset_windows": len(dataset),
        "steps": len(losses),
        "batch_size": args.batch_size,
        "parameter_counts": model.parameter_counts(),
        "losses": losses,
        "memory": memory,
        "wall_seconds": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
