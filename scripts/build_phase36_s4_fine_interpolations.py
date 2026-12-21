#!/usr/bin/env python3
import copy
import json
from pathlib import Path

import torch


CURRENT = Path("results/phase33_residual_contact/full_s1600_lr5e6/model_final.pt")
TRAINED = Path("results/phase36_focused_recovery/spatial4_flow_s800/model_final.pt")
ROOT = Path("results/phase36_interpolation")


def main():
    current = torch.load(CURRENT, map_location="cpu")
    trained = torch.load(TRAINED, map_location="cpu")
    for alpha in (0.05, 0.10, 0.15, 0.20):
        output = copy.deepcopy(current)
        changed = 0
        for key, left in current["model"].items():
            right = trained["model"][key]
            if left.is_floating_point():
                value = left.to(torch.float64).lerp(right.to(torch.float64), alpha).to(left.dtype)
                output["model"][key] = value
                changed += int(not torch.equal(left, value))
            elif not torch.equal(left, right):
                raise RuntimeError(f"non-floating state differs: {key}")
        label = f"spatial4_alpha{int(alpha * 100):02d}"
        directory = ROOT / label
        directory.mkdir(parents=True, exist_ok=False)
        checkpoint = directory / "model_final.pt"
        torch.save(output, checkpoint)
        meta = {"schema_version":"phase36-checkpoint-interpolation-v1","task":"spatial4","alpha_trained":alpha,"current_checkpoint":str(CURRENT),"trained_checkpoint":str(TRAINED),"floating_tensors_changed":changed,"output_checkpoint":str(checkpoint)}
        (directory / "interpolation.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
