#!/usr/bin/env python3
"""Prove sparse dispatch equivalence and measure actual routed compute speed."""

from __future__ import annotations

import json
import time

import torch

from sparseroute_wam.models.sparse_joint_wam import SparseDynamics


def legacy(module: SparseDynamics, value: torch.Tensor):
    logits = module.router(value)
    top_values, top_indices = logits.topk(module.top_k, dim=-1)
    weights = top_values.softmax(dim=-1)
    expanded = value[:, :, None, :].expand(
        *value.shape[:-1], module.expert_count, value.shape[-1]
    )
    hidden = torch.nn.functional.silu(
        torch.einsum("...eh,eoh->...eo", expanded, module.expert_w1)
        + module.expert_b1
    )
    outputs = (
        torch.einsum("...eh,eoh->...eo", hidden, module.expert_w2)
        + module.expert_b2
    )
    gather_index = top_indices[..., None].expand(
        *top_indices.shape, value.shape[-1]
    )
    selected = outputs.gather(-2, gather_index)
    mixed = (selected * weights[..., None]).sum(dim=-2)
    route_probs = logits.softmax(dim=-1)
    balance = (
        route_probs.mean(dim=tuple(range(route_probs.ndim - 1))) ** 2
    ).sum()
    return value + mixed, top_indices, balance, logits


def equivalence() -> dict:
    torch.manual_seed(17)
    module = SparseDynamics(24, 8, 2).double()
    value_old = torch.randn(3, 5, 24, dtype=torch.float64, requires_grad=True)
    output_old = legacy(module, value_old)
    loss_old = output_old[0].square().mean() + 0.1 * output_old[2]
    loss_old.backward()
    old_input_grad = value_old.grad.detach().clone()
    old_parameter_grads = [parameter.grad.detach().clone() for parameter in module.parameters()]
    module.zero_grad(set_to_none=True)
    value_new = value_old.detach().clone().requires_grad_(True)
    output_new = module(value_new)
    loss_new = output_new[0].square().mean() + 0.1 * output_new[2]
    loss_new.backward()
    errors = [
        float((output_old[0] - output_new[0]).abs().max()),
        float((output_old[2] - output_new[2]).abs()),
        float((output_old[3] - output_new[3]).abs().max()),
        float((old_input_grad - value_new.grad).abs().max()),
    ]
    errors.extend(
        float((old - parameter.grad).abs().max())
        for old, parameter in zip(old_parameter_grads, module.parameters())
    )
    return {
        "routes_equal": bool(torch.equal(output_old[1], output_new[1])),
        "maximum_forward_or_gradient_error_float64": max(errors),
    }


def timed(device: torch.device, top_k: int) -> dict:
    torch.manual_seed(23)
    module = SparseDynamics(992, 8, top_k).to(device).eval()
    value = torch.randn(8, 8, 992, device=device)
    repetitions = 20
    with torch.inference_mode():
        for _ in range(3):
            legacy(module, value)
            module(value)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repetitions):
            legacy(module, value)
        if device.type == "cuda":
            torch.cuda.synchronize()
        legacy_seconds = time.perf_counter() - started
        started = time.perf_counter()
        for _ in range(repetitions):
            module(value)
        if device.type == "cuda":
            torch.cuda.synchronize()
        sparse_seconds = time.perf_counter() - started
    return {
        "device": str(device),
        "batch": 8,
        "horizon": 8,
        "hidden": 992,
        "experts": 8,
        "top_k": top_k,
        "repetitions": repetitions,
        "legacy_all_expert_ms": 1000.0 * legacy_seconds / repetitions,
        "true_sparse_dispatch_ms": 1000.0 * sparse_seconds / repetitions,
        "speedup": legacy_seconds / sparse_seconds,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {
        "equivalence": equivalence(),
        "timing_top1": timed(device, 1),
        "timing_top2": timed(device, 2),
    }
    result["passed"] = (
        result["equivalence"]["routes_equal"]
        and result["equivalence"]["maximum_forward_or_gradient_error_float64"] < 1e-10
        and result["timing_top1"]["speedup"] > 1.0
    )
    print(json.dumps(result, sort_keys=True))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
