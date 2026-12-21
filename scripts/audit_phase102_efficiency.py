#!/usr/bin/env python3
"""Build a deterministic EI-WAM parameter/storage/latency evidence bundle.

This audit is intentionally CPU-only.  It reads checkpoint payloads and the
already-frozen official RLBench validation summaries; it does not run policy
inference, touch sealed-test states, or infer missing GPU-hours.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint is not a mapping: {path}")
    return payload


def tensor_numel(mapping: dict[str, Any]) -> int:
    return sum(value.numel() for value in mapping.values() if torch.is_tensor(value))


def checkpoint_record(path: Path, tensor_key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = load_checkpoint(path)
    tensors = payload.get(tensor_key)
    if not isinstance(tensors, dict):
        raise KeyError(f"{path} has no tensor mapping {tensor_key!r}")
    record = {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "file_bytes": path.stat().st_size,
        "file_mib": path.stat().st_size / (1024**2),
        "tensor_count": sum(torch.is_tensor(value) for value in tensors.values()),
        "tensor_numel": tensor_numel(tensors),
    }
    return payload, record


def latency_record(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("benchmark") != "rlbench" or data.get("split") != "validation":
        raise ValueError(f"not an RLBench validation summary: {path}")
    if data.get("sealed_test_used") is not False:
        raise ValueError(f"sealed-test contamination flag is not false: {path}")
    policy = data["policy_act_latency_ms"]
    environment = data["environment_step_latency_ms"]
    return {
        "path": str(path.resolve()),
        "sha256": sha256(path),
        "tasks": data["tasks"],
        "successes": data["micro_successes"],
        "trials": data["micro_trials"],
        "success_rate": data["micro_success_rate"],
        "policy_act_weighted_mean_ms": policy["weighted_mean_ms"],
        "policy_act_median_rollout_p50_ms": policy["median_rollout_p50_ms"],
        "policy_act_median_rollout_p95_ms": policy["median_rollout_p95_ms"],
        "environment_step_weighted_mean_ms": environment["weighted_mean_ms"],
        "environment_step_median_rollout_p95_ms": environment["median_rollout_p95_ms"],
        "sealed_test_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/phase102_cross_embodiment_efficiency/summary.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()

    base_path = root / "results/phase52_hard15_finetune/all_s300_lr5e4/model_final.pt"
    phase82_path = root / "results/phase82_rlbench_query_spatial_full10k/adapter_best.pt"
    phase94_path = root / "results/phase94_rlbench_multitask_correction_r8/adapter_best.pt"
    arx_dir = root / "results/phase72_eiwam_full_arx5_selection/adapters"

    base_payload, base = checkpoint_record(base_path, "model")
    phase82_payload, phase82 = checkpoint_record(phase82_path, "adapter")
    phase94_payload, phase94 = checkpoint_record(phase94_path, "adapter")

    base_params = base["tensor_numel"]
    if base_params != 47_570_534:
        raise AssertionError(f"unexpected Phase52 parameter count: {base_params}")

    for name, payload, record in (
        ("phase82", phase82_payload, phase82),
        ("phase94", phase94_payload, phase94),
    ):
        counts = payload.get("parameter_counts")
        if not isinstance(counts, dict):
            raise KeyError(f"{name} has no parameter_counts")
        expected_total = base_params + record["tensor_numel"]
        if counts.get("total") != expected_total:
            raise AssertionError(
                f"{name} total mismatch: metadata={counts.get('total')} computed={expected_total}"
            )
        if payload.get("test_data_used") is not False:
            raise AssertionError(f"{name} does not prove test_data_used=false")
        record["parameter_counts_metadata"] = counts
        record["base_checkpoint_sha256"] = payload.get("base_checkpoint_sha256")
        record["test_data_used"] = False

    base_sha = base["sha256"]
    if phase82["base_checkpoint_sha256"] != base_sha or phase94["base_checkpoint_sha256"] != base_sha:
        raise AssertionError("RLBench checkpoints do not reference the audited Phase52 base")

    route = phase94_payload["adapter"]
    down = route.get("rlbench_task_action_down.weight")
    up = route.get("rlbench_task_action_up")
    if not (torch.is_tensor(down) and torch.is_tensor(up) and up.ndim == 3):
        raise AssertionError("Phase94 sparse task-action route tensors are missing")
    route_stored = down.numel() + up.numel()
    route_active_one_task = down.numel() + up[0].numel()
    phase82_adapter_params = phase82["tensor_numel"]
    phase94_adapter_params = phase94["tensor_numel"]
    if phase94_adapter_params - phase82_adapter_params != route_stored:
        raise AssertionError("Phase94 payload delta does not equal sparse-route parameters")

    arx_records: dict[str, Any] = {}
    for path in sorted(arx_dir.glob("*.pt")):
        payload, record = checkpoint_record(path, "adapter")
        counts = payload.get("parameter_counts")
        if not isinstance(counts, dict):
            raise KeyError(f"{path} has no parameter_counts")
        if payload.get("base_checkpoint_sha256") != base_sha:
            raise AssertionError(f"{path} does not reference the audited Phase52 base")
        if counts.get("total") != base_params + record["tensor_numel"]:
            raise AssertionError(f"{path} parameter metadata mismatch")
        record["parameter_counts_metadata"] = counts
        record["base_checkpoint_sha256"] = payload.get("base_checkpoint_sha256")
        arx_records[path.stem] = record
    if len(arx_records) != 7:
        raise AssertionError(f"expected seven ARX5 adapters, found {len(arx_records)}")

    latency_paths = {
        "phase82_reach_target_25": root
        / "results/phase82_rlbench_query_spatial_full10k/eval_validation_reach25/official_summary_validation25.json",
        "phase82_open_box_control_5": root
        / "results/phase82_rlbench_query_spatial_full10k/eval_open_box_validation5_control/official_summary.json",
        "phase84_slide_recovery_5": root
        / "results/phase84_rlbench_contact_recovery/eval_slide_validation5/official_summary.json",
        "phase86_open_box_recovery_5": root
        / "results/phase86_rlbench_pose_tube_recovery/eval_open_box_validation5/official_summary.json",
    }
    latency = {name: latency_record(path) for name, path in latency_paths.items()}

    arx_adapter_counts = {record["tensor_numel"] for record in arx_records.values()}
    output = {
        "schema": "sparseroute-wam.phase102-cross-embodiment-efficiency.v1",
        "measurement_contract": {
            "parameter_source": "checkpoint tensor payloads, verified against embedded metadata",
            "latency_source": "previously frozen official RLBench validation summaries",
            "new_gpu_inference_run": False,
            "sealed_test_used": False,
            "gpu_hours_status": "missing: no authoritative start/end telemetry; do not infer from file timestamps",
            "peak_training_vram_status": "missing for RLBench formal run; requires an instrumented rerun or original telemetry",
        },
        "phase52_shared_backbone": base,
        "rlbench_phase82_embodiment_adapter": {
            **phase82,
            "adapter_overhead_vs_backbone_percent": 100.0 * phase82_adapter_params / base_params,
            "full_model_parameters": base_params + phase82_adapter_params,
        },
        "rlbench_phase94_unified_sparse_route": {
            **phase94,
            "full_model_parameters": base_params + phase94_adapter_params,
            "stored_sparse_route_parameters": route_stored,
            "active_sparse_route_parameters_per_selected_task": route_active_one_task,
            "stored_route_percent_of_backbone": 100.0 * route_stored / base_params,
            "active_route_percent_of_backbone": 100.0 * route_active_one_task / base_params,
            "active_full_model_parameters_when_route_selected": base_params
            + phase82_adapter_params
            + route_active_one_task,
            "inactive_task_specific_up_parameters_per_selected_task": route_stored
            - route_active_one_task,
        },
        "arx5_embodiment_adapters": {
            "per_task": arx_records,
            "all_adapter_parameter_counts_equal": len(arx_adapter_counts) == 1,
            "adapter_parameters_per_task": next(iter(arx_adapter_counts)),
            "adapter_overhead_vs_backbone_percent": 100.0
            * next(iter(arx_adapter_counts))
            / base_params,
            "full_model_parameters_per_selected_task": base_params
            + next(iter(arx_adapter_counts)),
        },
        "closed_loop_latency_evidence": latency,
        "interpretation_boundary": (
            "Checkpoint counts and recorded validation latency are auditable efficiency evidence. "
            "They do not establish peak VRAM or GPU-hours, and validation is used for development "
            "gates/method selection rather than training supervision; sealed test remains unused."
        ),
    }

    output_path = args.output if args.output.is_absolute() else root / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output_path), "sha256": sha256(output_path)}, indent=2))


if __name__ == "__main__":
    main()
