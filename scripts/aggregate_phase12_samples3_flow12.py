#!/usr/bin/env python3
import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
SEEDS = (20260834, 20260835, 20260836, 20260837)
NEW_PATHS = {
    20260834: ROOT / "results/phase12_zero_param_combo_screen_seed20260834_state0/samples3_flow12/result.json",
    20260835: ROOT / "results/phase12_samples3_flow12_multiseed_state0/seed20260835/result.json",
    20260836: ROOT / "results/phase12_samples3_flow12_multiseed_state0/seed20260836/result.json",
    20260837: ROOT / "results/phase12_samples3_flow12_multiseed_state0/seed20260837/result.json",
}
OLD_PATHS = {
    seed: ROOT / f"results/phase10_closedloop_phase9_minopen4_seed{seed}_state0/result.json"
    for seed in SEEDS
}


def episode_map(path: Path) -> dict[tuple[str, int], dict]:
    payload = json.loads(path.read_text())
    rows = {}
    for suite, result in payload.items():
        if not suite.startswith("libero_"):
            continue
        for task in result["tasks"]:
            assert task["trials"] == 1
            rows[(suite, int(task["task_id"]))] = {
                "success": bool(task["rollouts"][0]["success"]),
                "task_name": task["task_name"],
            }
    assert len(rows) == 40
    return rows


def exact_mcnemar(gains: int, losses: int) -> float:
    n = gains + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(gains, losses) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> None:
    gains = losses = same_success = same_failure = 0
    changed = []
    seed_rows = []
    suite_new = {}
    suite_old = {}
    for seed in SEEDS:
        new = episode_map(NEW_PATHS[seed])
        old = episode_map(OLD_PATHS[seed])
        assert new.keys() == old.keys()
        new_successes = sum(row["success"] for row in new.values())
        old_successes = sum(row["success"] for row in old.values())
        seed_rows.append({
            "seed": seed,
            "new_successes": new_successes,
            "reference_successes": old_successes,
            "delta": new_successes - old_successes,
        })
        for key in sorted(new):
            suite, task_id = key
            a = new[key]["success"]
            b = old[key]["success"]
            suite_new[suite] = suite_new.get(suite, 0) + int(a)
            suite_old[suite] = suite_old.get(suite, 0) + int(b)
            if a and not b:
                gains += 1
            elif b and not a:
                losses += 1
            elif a:
                same_success += 1
            else:
                same_failure += 1
            if a != b:
                changed.append({
                    "seed": seed,
                    "suite": suite,
                    "task_id": task_id,
                    "task_name": new[key]["task_name"],
                    "candidate_success": a,
                    "reference_success": b,
                })

    new_total = sum(row["new_successes"] for row in seed_rows)
    old_total = sum(row["reference_successes"] for row in seed_rows)
    summary = {
        "schema": "sparseroute-wam.phase12-zero-param-multiseed.v1",
        "method": "action_route_w0p02_minopen4_samples3_flow12",
        "protocol": {
            "seeds": list(SEEDS),
            "episodes_per_seed": 40,
            "initial_state_index": 0,
            "minimum_open_calls": 4,
            "action_samples": 3,
            "flow_steps": 12,
            "action_commit_steps": 1,
            "additional_parameters": 0,
            "flow_function_evaluations_per_action": 36,
            "reference_flow_function_evaluations_per_action": 8,
        },
        "candidate": {
            "successes": new_total,
            "episodes": 160,
            "success_rate": new_total / 160,
            "suite_successes": suite_new,
            "seed_rows": seed_rows,
        },
        "reference_minopen4": {
            "successes": old_total,
            "episodes": 160,
            "success_rate": old_total / 160,
            "suite_successes": suite_old,
        },
        "delta": {
            "successes": new_total - old_total,
            "success_rate": (new_total - old_total) / 160,
        },
        "paired_episode_analysis": {
            "gains": gains,
            "losses": losses,
            "net_gains": gains - losses,
            "same_success": same_success,
            "same_failure": same_failure,
            "discordant_pairs": gains + losses,
            "exact_mcnemar_two_sided_p": exact_mcnemar(gains, losses),
            "changed_episodes": changed,
        },
    }
    output = ROOT / "results/phase12_samples3_flow12_vs_minopen4.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")

    pareto_path = ROOT / "results/phase10_four_suite_pareto.json"
    pareto = json.loads(pareto_path.read_text())
    reference = pareto["variants"]["action_route_w0p02_minopen4"]
    pareto["schema"] = "sparseroute-wam.phase12-four-suite-pareto.v1"
    pareto["best_variant"] = "action_route_w0p02_minopen4_samples3_flow12"
    pareto["variants"]["action_route_w0p02_minopen4_samples3_flow12"] = {
        **{key: value for key, value in reference.items() if key not in {"paired_episode_analysis", "closedloop_success_rate"}},
        "closedloop_success_rate": new_total / 160,
        "action_samples": 3,
        "flow_steps": 12,
        "action_commit_steps": 1,
        "flow_function_evaluations_per_action": 36,
        "relative_flow_function_evaluations": 4.5,
        "additional_parameters": 0,
        "paired_episode_analysis": summary["paired_episode_analysis"],
        "vs_minopen4_success_rate_delta": (new_total - old_total) / 160,
    }
    pareto_path.write_text(json.dumps(pareto, indent=2) + "\n")
    print(json.dumps({
        "new": f"{new_total}/160",
        "reference": f"{old_total}/160",
        "gains": gains,
        "losses": losses,
        "p": summary["paired_episode_analysis"]["exact_mcnemar_two_sided_p"],
        "suite_new": suite_new,
        "suite_old": suite_old,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
