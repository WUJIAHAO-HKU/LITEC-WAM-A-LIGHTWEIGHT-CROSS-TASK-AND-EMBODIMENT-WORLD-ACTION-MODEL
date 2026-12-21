#!/usr/bin/env python3
"""Compose fixed train-only all-action residual MLP heads into an ensemble."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.inputs) != len(args.weights) or not args.inputs:
        parser.error("--inputs and --weights must have the same non-zero length")
    total = sum(args.weights)
    if total <= 0:
        parser.error("ensemble weights must have positive sum")
    weights = [value / total for value in args.weights]
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    if any(payload.get("fit_split") != "train" for payload in payloads):
        raise ValueError("every ensemble member must be fitted on train")
    if len({payload.get("task") for payload in payloads}) != 1:
        raise ValueError("ensemble members must target the same task")
    members = [payload["selected"] for payload in payloads]
    member_types = {member.get("type") for member in members}
    valid_types = {
        "state_conditioned_action_mlp",
        "plan_history_conditioned_action_mlp",
    }
    if not member_types or not member_types <= valid_types:
        raise ValueError("ensemble members must be all-action residual MLPs")
    if len(member_types) == 1:
        member_type = next(iter(member_types))
        ensemble_type = (
            "state_conditioned_action_mlp_ensemble"
            if member_type == "state_conditioned_action_mlp"
            else "plan_history_conditioned_action_mlp_ensemble"
        )
    else:
        ensemble_type = "mixed_action_mlp_ensemble"
    output = {
        "schema": "sparseroute-wam.arx5-action-residual-mlp-ensemble.v1",
        "fit_split": "train",
        "selection_split": "train_episode_hash_20pct",
        "task": payloads[0]["task"],
        "selected": {
            "name": "equal_train_selected_action_mlp_ensemble",
            "type": ensemble_type,
            "weights": weights,
            "members": members,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "weights": weights}, indent=2))


if __name__ == "__main__":
    main()
