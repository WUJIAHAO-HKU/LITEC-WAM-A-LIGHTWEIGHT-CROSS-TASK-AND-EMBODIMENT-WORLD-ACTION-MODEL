import json
from pathlib import Path

import pytest

from summarize_rlbench_closed_loop import summarize, wilson_interval


def _latency(total: float, count: int, p50: float, p95: float, maximum: float) -> dict:
    return {
        "count": count,
        "total": total,
        "mean": total / count,
        "p50": p50,
        "p95": p95,
        "max": maximum,
    }


def test_summarize_official_validation_rollouts(tmp_path: Path) -> None:
    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "benchmark": "rlbench",
                "protocol": "mt15_v1",
                "split": "validation",
                "seed_base": 740000,
                "rollouts": [
                    {
                        "task": "open_box",
                        "success": True,
                        "error": None,
                        "steps": 10,
                        "rollout_wall_seconds": 2.0,
                        "policy_act_latency_ms": _latency(10.0, 2, 4.0, 6.0, 7.0),
                        "environment_step_latency_ms": _latency(30.0, 2, 14.0, 16.0, 17.0),
                    },
                    {
                        "task": "open_box",
                        "success": False,
                        "error": None,
                        "steps": 20,
                        "rollout_wall_seconds": 3.0,
                        "policy_act_latency_ms": _latency(30.0, 3, 8.0, 12.0, 13.0),
                        "environment_step_latency_ms": _latency(60.0, 3, 18.0, 22.0, 23.0),
                    },
                ],
            }
        )
    )
    summary = summarize(result)
    assert summary["sealed_test_used"] is False
    assert summary["micro_successes"] == 1
    assert summary["micro_trials"] == 2
    assert summary["macro_success_rate"] == 0.5
    assert summary["per_task"]["open_box"]["success_rate"] == 0.5
    assert summary["policy_act_latency_ms"]["count"] == 5
    assert summary["policy_act_latency_ms"]["weighted_mean_ms"] == 8.0
    assert summary["policy_act_latency_ms"]["median_rollout_p95_ms"] == 9.0
    lower, upper = summary["micro_wilson_95"]
    assert 0.0 < lower < 0.5 < upper < 1.0


def test_rejects_non_development_seed(tmp_path: Path) -> None:
    result = tmp_path / "result.json"
    result.write_text(
        json.dumps(
            {
                "benchmark": "rlbench",
                "protocol": "mt15_v1",
                "split": "validation",
                "seed_base": 750000,
                "rollouts": [{"task": "open_box", "success": True}],
            }
        )
    )
    with pytest.raises(ValueError, match="development seed"):
        summarize(result)


def test_summarize_legacy_rollout_without_timing_fields(tmp_path: Path) -> None:
    result = tmp_path / "legacy_result.json"
    result.write_text(
        json.dumps(
            {
                "benchmark": "rlbench",
                "protocol": "mt15_v1",
                "split": "validation",
                "seed_base": 740000,
                "rollouts": [
                    {
                        "task": "open_box",
                        "success": False,
                        "error": None,
                        "steps": 400,
                    }
                ],
            }
        )
    )
    summary = summarize(result)
    task = summary["per_task"]["open_box"]
    assert task["success_rate"] == 0.0
    assert task["mean_steps"] == 400.0
    assert task["mean_rollout_wall_seconds"] is None
    assert task["policy_act_latency_ms"]["count"] == 0
    assert task["policy_act_latency_ms"]["weighted_mean_ms"] is None


def test_wilson_interval_handles_zero_trials() -> None:
    assert wilson_interval(0, 0) == [0.0, 0.0]
