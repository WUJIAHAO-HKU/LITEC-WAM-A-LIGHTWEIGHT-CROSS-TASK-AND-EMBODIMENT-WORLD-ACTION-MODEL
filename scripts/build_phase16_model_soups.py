from __future__ import annotations

import copy
from pathlib import Path

import torch


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
CHECKPOINTS = {
    seed: ROOT / f"results/phase9_four_suite_action_route_w0p02_h776_seed{seed}/model_final.pt"
    for seed in (20260834, 20260835, 20260836, 20260837)
}
VARIANTS = {
    "mix34_36_a01": {20260834: 0.99, 20260836: 0.01},
    "mix34_36_a025": {20260834: 0.975, 20260836: 0.025},
    "mix34_36_a05": {20260834: 0.95, 20260836: 0.05},
    "mix34_36_a10": {20260834: 0.90, 20260836: 0.10},
    "mix34_36_a25": {20260834: 0.75, 20260836: 0.25},
    "mix34_36_a50": {20260834: 0.50, 20260836: 0.50},
    "avg4": {20260834: 0.25, 20260835: 0.25, 20260836: 0.25, 20260837: 0.25},
}


def main() -> None:
    payloads = {
        seed: torch.load(path, map_location="cpu", weights_only=False)
        for seed, path in CHECKPOINTS.items()
    }
    base = payloads[20260834]
    base_keys = tuple(base["model"])
    for seed, payload in payloads.items():
        if payload["schema"] != base["schema"]:
            raise RuntimeError(f"schema mismatch for {seed}")
        if payload["model_config"] != base["model_config"]:
            raise RuntimeError(f"model config mismatch for {seed}")
        if tuple(payload["model"]) != base_keys:
            raise RuntimeError(f"state key/order mismatch for {seed}")

    for label, weights in VARIANTS.items():
        if abs(sum(weights.values()) - 1.0) > 1e-12:
            raise RuntimeError(f"weights do not sum to one for {label}")
        model = {}
        for key in base_keys:
            tensors = [(payloads[seed]["model"][key], weight) for seed, weight in weights.items()]
            reference = tensors[0][0]
            if any(tensor.shape != reference.shape or tensor.dtype != reference.dtype for tensor, _ in tensors):
                raise RuntimeError(f"tensor mismatch for {label}:{key}")
            if torch.is_floating_point(reference):
                merged = torch.zeros(reference.shape, dtype=torch.float64)
                for tensor, weight in tensors:
                    merged.add_(tensor.to(torch.float64), alpha=weight)
                model[key] = merged.to(reference.dtype)
            else:
                if any(not torch.equal(tensor, reference) for tensor, _ in tensors[1:]):
                    raise RuntimeError(f"nonfloating state mismatch for {label}:{key}")
                model[key] = reference.clone()

        output = copy.deepcopy(base)
        output["model"] = model
        output["seed"] = 0
        output["model_soup"] = {
            "method": "aligned_parameter_weighted_average",
            "weights": {str(seed): weight for seed, weight in weights.items()},
            "route_alignment": "shared_supervised_phase_expert_indices",
        }
        out_dir = ROOT / f"results/phase16_model_soup_{label}"
        out_dir.mkdir(parents=True, exist_ok=True)
        temporary = out_dir / "model_final.pt.tmp"
        torch.save(output, temporary)
        temporary.replace(out_dir / "model_final.pt")
        print(label, sum(t.numel() for t in model.values()))


if __name__ == "__main__":
    main()
