#!/usr/bin/env python3
"""Check frozen-context route warm start, ablation, and gradient isolation."""

from pathlib import Path

import numpy as np
import torch

from sparseroute_wam.models.rlbench_keypose_route import RLBenchPointRoute
from train_rlbench_direct_point_route import warm_start


def main() -> None:
    checkpoint_path = Path(
        "/root/blockdata1/eiwam_rlbench_results/phase1764_dual_anchor_region_loss/route_best.pt"
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    vocabulary = list(checkpoint["tasks"])
    old = RLBenchPointRoute(8, len(vocabulary), rank=256, point_width=64,
                            queries=8, gripper_steps=1,
                            contact_anchor=True, completion_anchor=True)
    old.load_state_dict(checkpoint["route"], strict=True)
    new = RLBenchPointRoute(8, len(vocabulary), rank=256, point_width=64,
                            queries=8, gripper_steps=1,
                            contact_anchor=True, completion_anchor=True,
                            world_context_dim=776)
    warm_start(new, checkpoint_path, vocabulary)
    point_path = Path(
        "/root/blockdata1/eiwam_rlbench_data/phase1779_dual_task_anchor_recovery/"
        "point_cache/pick_and_lift/variation0/episode0.points.npy"
    )
    state_path = Path(str(point_path).replace(".points.npy", ".states.npy"))
    context_path = Path(
        "/root/blockdata1/eiwam_rlbench_data/phase1784_frozen_context_cache/"
        "pick_and_lift/variation0/episode0.context.npy"
    )
    points = torch.from_numpy(np.asarray(np.load(point_path, mmap_mode="r")[:3], np.float32).copy())
    states = torch.from_numpy(np.asarray(np.load(state_path, mmap_mode="r")[:3]).copy())
    contexts = torch.from_numpy(np.asarray(np.load(context_path, mmap_mode="r")[:3], np.float32).copy())
    task = torch.full((3,), vocabulary.index("pick_and_lift"), dtype=torch.long)
    old.eval(); new.eval()
    with torch.no_grad():
        baseline = old(points, states, task)
        zero_gate = new(points, states, task, world_context=contexts)
        ablated = new(points, states, task, world_context=contexts,
                      world_context_scale=0)
    assert torch.equal(baseline, zero_gate)
    assert torch.equal(baseline, ablated)
    for name, parameter in new.named_parameters():
        parameter.requires_grad_(name.startswith("world_context_"))
    loss = new(points, states, task, world_context=contexts).sum()
    loss.backward()
    assert new.world_context_gate.grad is not None
    assert torch.isfinite(new.world_context_gate.grad)
    assert all(parameter.grad is None for name, parameter in new.named_parameters()
               if not name.startswith("world_context_"))
    print({"warm_start_exact": True, "ablation_exact": True,
           "world_gate_grad": float(new.world_context_gate.grad),
           "frozen_route_gradients": 0})
    trained = torch.load(
        "/root/blockdata1/eiwam_rlbench_results/phase1785b_frozen_wam_context_world_only/route_best.pt",
        map_location="cpu",
    )
    print({"trained_world_gate": float(torch.tanh(
        trained["route"]["world_context_gate"])),
           "selected_parameter_count": trained["selected_parameter_count"],
           "stored_parameter_count": trained["stored_parameter_count"],
           "world_context_dim": trained["world_context_dim"],
           "world_only_training": trained["world_only_training"]})


if __name__ == "__main__":
    main()
