from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from audit_cross_embodiment_retention import audit


def _save(path: Path, prefix: str, base_sha: str, test_data_used=False) -> None:
    torch.save(
        {
            "base_checkpoint_sha256": base_sha,
            "test_data_used": test_data_used,
            "adapter": {f"{prefix}_weight": torch.ones(1)},
        },
        path,
    )


def _fixture(tmp_path: Path, arx5_prefix: str = "arx5") -> tuple[Path, ...]:
    base = tmp_path / "base.pt"
    base.write_bytes(b"frozen-base")
    import hashlib

    base_sha = hashlib.sha256(base.read_bytes()).hexdigest()
    rlbench = tmp_path / "rlbench.pt"
    arx5 = tmp_path / "arx5.pt"
    _save(rlbench, "rlbench", base_sha)
    _save(arx5, arx5_prefix, base_sha)
    adapter_map = tmp_path / "adapter_map.json"
    adapter_map.write_text(json.dumps({"task": str(arx5)}))
    prior = tmp_path / "prior.json"
    prior.write_text(
        json.dumps(
            {
                "base_checkpoint_sha256": base_sha,
                "retention_gate_passed": True,
                "all_routes_share_exact_base_checkpoint": True,
                "all_non_embedding_tensors_exact": True,
                "all_existing_task_embedding_rows_exact": True,
                "all_adapter_payloads_exclude_backbone_tensors": True,
            }
        )
    )
    return base, rlbench, adapter_map, prior


def test_cross_embodiment_parameter_audit_passes(tmp_path: Path) -> None:
    base, rlbench, adapter_map, prior = _fixture(tmp_path)
    result = audit(tmp_path, base, rlbench, adapter_map, prior)
    assert result["parameter_level_retention_gate_passed"] is True
    assert result["all_routes_share_exact_base_checkpoint"] is True
    assert result["all_adapter_namespaces_isolated"] is True
    assert result["rlbench_arx5_adapter_key_sets_disjoint"] is True
    assert "closed-loop" in result["behavioral_retention_status"]


def test_cross_embodiment_parameter_audit_rejects_namespace_leak(tmp_path: Path) -> None:
    base, rlbench, adapter_map, prior = _fixture(tmp_path, arx5_prefix="rlbench")
    with pytest.raises(RuntimeError, match="parameter_level_retention_gate_passed"):
        audit(tmp_path, base, rlbench, adapter_map, prior)
