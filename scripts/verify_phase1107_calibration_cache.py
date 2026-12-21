#!/usr/bin/env python3
import json
import time
from pathlib import Path

import numpy as np
import torch

from run_eiwam_robochallenge import EIWAMARX5Policy


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CALIBRATION = ROOT / "results/phase1105_wipe_robust_residual/context_plan_history_tail0p0/candidate_h256_margin05.json"


def reference(member, actions, state_history, context, device):
    action = torch.from_numpy(actions).to(device)
    history = torch.from_numpy(state_history).to(device)
    features = torch.cat((context.reshape(1, -1), torch.cat((action.flatten(), history.flatten()))[None]), dim=-1)
    hidden = (features - torch.tensor(member["feature_mean"], device=device)) / torch.tensor(member["feature_std"], device=device)
    for layer in member["layers"]:
        hidden = torch.nn.functional.linear(
            hidden,
            torch.tensor(layer["weight"], device=device),
            torch.tensor(layer["bias"], device=device),
        )
        if layer["activation"] == "gelu":
            hidden = torch.nn.functional.gelu(hidden)
    result = action[:1] + hidden * torch.tensor(member["output_scale"], device=device)
    return torch.maximum(
        torch.minimum(result, torch.tensor(member["maximum"], device=device)),
        torch.tensor(member["minimum"], device=device),
    )


def main():
    policy = EIWAMARX5Policy(
        base_checkpoint=ROOT / "results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt",
        adapter_checkpoint=ROOT / "results/phase60_eiwam_wipe_p14x4_lr2e5_s2500/adapter_best_firststep.pt",
        manifest=ROOT / "manifests/robochallenge_arx5_eiwam_v4_7tasks.json",
        task="wipe_the_table",
        gripper_calibration=CALIBRATION,
    )
    member = policy.gripper_calibration
    rng = np.random.default_rng(20260910)
    actions = rng.normal(size=(8, 7)).astype(np.float32)
    state = rng.normal(size=14).astype(np.float32)
    history = rng.normal(size=(5, 14)).astype(np.float32)
    context = torch.from_numpy(rng.normal(size=776).astype(np.float32)).to(policy.device)
    expected = reference(member, actions, history, context, policy.device)
    actual = policy._mlp_action(member, actions, state, history, context)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(100):
        repeated = policy._mlp_action(member, actions, state, history, context)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    parameters = sum(
        len(layer["bias"]) + len(layer["weight"]) * len(layer["weight"][0])
        for layer in member["layers"]
    )
    print(json.dumps({
        "allclose": bool(torch.allclose(expected, actual, rtol=0.0, atol=0.0)),
        "repeat_allclose": bool(torch.allclose(actual, repeated, rtol=0.0, atol=0.0)),
        "max_abs_difference": float((expected - actual).abs().max()),
        "cached_tensors": len(policy._calibration_tensor_cache),
        "head_parameters": parameters,
        "steady_head_median_proxy_ms": elapsed / 100 * 1000,
    }, indent=2))


if __name__ == "__main__":
    main()
