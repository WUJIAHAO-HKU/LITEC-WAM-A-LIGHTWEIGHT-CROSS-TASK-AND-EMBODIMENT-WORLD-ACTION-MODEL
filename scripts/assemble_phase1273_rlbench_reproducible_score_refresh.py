#!/usr/bin/env python3
"""Assemble a reproducible MT15 score refresh using the fixed-state ToiletUp gate.

The policy is unchanged.  Phase1272 repeats the historical Phase1145 result
(7/8, same sole failure seed) with a single simulator.  Fixed-state replay
preserves RGB exactly; point clouds are accepted by numerical replay tolerance
rather than byte hash because CoppeliaSim reconstruction varies by micrometres.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TASK = "toilet_seat_up"
SEEDS = tuple(range(730072, 730080))
EXPECTED_SUCCESSES = {730072, 730073, 730074, 730075, 730076, 730077, 730078}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--toilet-root",
        type=Path,
        default=Path(
            "/root/blockdata1/eiwam_rlbench_results/"
            "phase1272_rlbench_toilet_up_fixed_gate_repro_seq"
        ),
    )
    parser.add_argument(
        "--historical-root",
        type=Path,
        default=Path(
            "/root/blockdata/SparseRoute-WAM-Paper/results/"
            "phase1145_rlbench_toilet_up_fixed_gate_baseline"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/root/blockdata1/eiwam_rlbench_results/"
            "phase1273_rlbench_unified_reproducible_score_refresh"
        ),
    )
    args = parser.parse_args()
    project = args.project_root.resolve()
    champion_path = project / "results/phase1201_rlbench_unified_champion/summary.json"
    candidate_path = args.toilet_root / "summary.json"
    historical_path = args.historical_root / "summary.json"
    champion = load_json(champion_path)
    candidate = load_json(candidate_path)
    historical = load_json(historical_path)

    for name, summary in (("candidate", candidate), ("historical", historical)):
        protocol = summary.get("protocol", {})
        policy = summary.get("policy", {})
        if protocol.get("official_validation_used") is not False:
            raise RuntimeError(f"{name}: official validation isolation not proven")
        if protocol.get("sealed_test_used") is not False:
            raise RuntimeError(f"{name}: sealed test isolation not proven")
        if policy.get("shared_adapter_frozen") is not True:
            raise RuntimeError(f"{name}: shared adapter is not frozen")
        if policy.get("simulator_privileged_state_used") is not False:
            raise RuntimeError(f"{name}: privileged state isolation not proven")
        if policy.get("official_validation_data_used") is not False:
            raise RuntimeError(f"{name}: official validation data isolation not proven")
        if policy.get("sealed_test_data_used") is not False:
            raise RuntimeError(f"{name}: sealed test data isolation not proven")
        if policy.get("adapter_sha256") != champion["policy"]["adapter_sha256"]:
            raise RuntimeError(f"{name}: adapter hash differs from Phase1201")
        if (summary.get("successes"), summary.get("trials"), summary.get("errors")) != (7, 8, 0):
            raise RuntimeError(f"{name}: expected a complete 7/8 zero-error gate")

    rows: list[dict] = []
    for seed in SEEDS:
        rollout_path = (
            args.toilet_root
            / "closed_loop_gate"
            / f"{TASK}_seed{seed}"
            / f"{TASK}.json"
        )
        payload = load_json(rollout_path)
        if payload.get("evaluation_complete") is not True:
            raise RuntimeError(f"incomplete rollout: {rollout_path}")
        values = payload.get("rollouts", [])
        if len(values) != 1:
            raise RuntimeError(f"expected exactly one rollout: {rollout_path}")
        row = values[0]
        if row.get("task") != TASK or int(row.get("seed", -1)) != seed:
            raise RuntimeError(f"task/seed mismatch: {rollout_path}")
        if row.get("validation_task_state") is not None:
            raise RuntimeError(f"privileged validation state present: {rollout_path}")
        expected = row.get("initial_observation_fingerprint", {})
        actual = row.get("actual_initial_observation_fingerprint", {})
        if expected.get("front_rgb_sha256") != actual.get("front_rgb_sha256"):
            raise RuntimeError(f"RGB replay mismatch: {rollout_path}")
        metrics = row.get("fixed_state_replay_metrics", {})
        limits = {
            "max_position_error_m": 1e-6,
            "max_quaternion_error": 1e-6,
            "rgb_mae": 0.0,
            "rgb_max_abs_error": 0.0,
            "point_cloud_mae_m": 1e-6,
            "point_cloud_max_abs_error_m": 3e-5,
        }
        for key, limit in limits.items():
            value = float(metrics.get(key, float("inf")))
            if value > limit:
                raise RuntimeError(f"{key}={value} exceeds {limit}: {rollout_path}")
        rows.append(row)

    observed = {int(row["seed"]) for row in rows if bool(row["success"])}
    if observed != EXPECTED_SUCCESSES:
        raise RuntimeError(f"unexpected Phase1272 success set: {sorted(observed)}")

    per_task = dict(champion["per_task"])
    per_task[TASK] = {
        "successes": 7,
        "trials": 8,
        "success_rate": 0.875,
        "errors": 0,
        "error_types": {},
        "whole_task_source": str(args.toilet_root),
    }
    successes = sum(int(value["successes"]) for value in per_task.values())
    trials = sum(int(value["trials"]) for value in per_task.values())
    if (successes, trials) != (105, 120):
        raise RuntimeError(f"unexpected aggregate: {successes}/{trials}")

    provenance = dict(champion["policy"]["whole_task_provenance"])
    provenance[TASK] = str(args.toilet_root)
    output = {
        "schema": "sparseroute-wam.rlbench-phase1273-unified-reproducible-score-refresh.v1",
        "protocol": champion["protocol"],
        "policy": {
            **champion["policy"],
            "whole_task_provenance": provenance,
            "toilet_up_reproducible_score_refresh": {
                "policy_changed": False,
                "historical_gate": str(args.historical_root),
                "historical_summary_sha256": sha256(historical_path),
                "sequential_reproduction_gate": str(args.toilet_root),
                "sequential_summary_sha256": sha256(candidate_path),
                "matching_success_seeds": sorted(EXPECTED_SUCCESSES),
                "matching_failure_seeds": [730079],
                "simulator_concurrency": 1,
                "fixed_state_rgb_exact": True,
                "point_cloud_max_abs_tolerance_m": 3e-5,
                "score_change_is_measurement_refresh_not_model_change": True,
                "official_validation_data_used": False,
                "sealed_test_data_used": False,
            },
        },
        "rollout_seeds": list(SEEDS),
        "successes": successes,
        "trials": trials,
        "errors": sum(int(value["errors"]) for value in per_task.values()),
        "micro_success_rate": successes / trials,
        "macro_success_rate": sum(
            float(value["success_rate"]) for value in per_task.values()
        ) / len(per_task),
        "per_task": per_task,
        "acceptance": {
            "parent": str(champion_path),
            "parent_successes": champion["successes"],
            "candidate_successes": successes,
            "strict_observed_score_gain": successes > int(champion["successes"]),
            "model_or_policy_changed": False,
            "interpretation": "reproducible fixed-state measurement refresh",
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "summary.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({
        "out": str(out_path),
        "successes": successes,
        "trials": trials,
        "macro_success_rate": output["macro_success_rate"],
        "toilet_up_successes": 7,
        "toilet_up_trials": 8,
    }, indent=2))


if __name__ == "__main__":
    main()
