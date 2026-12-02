#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
RESULTS = ROOT / "results"
SEEDS = (20260834, 20260835, 20260836, 20260837)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def summarize(path_template: str) -> dict:
    runs = []
    suite_successes = {suite: 0 for suite in SUITES}
    suite_trials = {suite: 0 for suite in SUITES}
    task_counts: dict[str, dict[str, int | str]] = {}
    for seed in SEEDS:
        path = RESULTS / path_template.format(seed=seed) / "result.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["run"]["progress"]["status"] != "completed":
            raise RuntimeError(f"incomplete result: {path}")
        successes = 0
        trials = 0
        for suite in SUITES:
            for task in payload[suite]["tasks"]:
                task_successes = int(task["successes"])
                task_trials = int(task["trials"])
                successes += task_successes
                trials += task_trials
                suite_successes[suite] += task_successes
                suite_trials[suite] += task_trials
                key = f"{suite}:{int(task['task_id']):02d}"
                row = task_counts.setdefault(
                    key,
                    {
                        "suite": suite,
                        "task_id": int(task["task_id"]),
                        "task_name": str(task["task_name"]),
                        "successes": 0,
                        "trials": 0,
                    },
                )
                row["successes"] = int(row["successes"]) + task_successes
                row["trials"] = int(row["trials"]) + task_trials
        if trials != 40:
            raise RuntimeError(f"unexpected trial count for seed {seed}: {trials}")
        runs.append(
            {
                "seed": seed,
                "successes": successes,
                "trials": trials,
                "success_rate": successes / trials,
            }
        )
    pooled_successes = sum(int(row["successes"]) for row in runs)
    pooled_trials = sum(int(row["trials"]) for row in runs)
    return {
        "runs": runs,
        "pooled_successes": pooled_successes,
        "pooled_trials": pooled_trials,
        "pooled_success_rate": pooled_successes / pooled_trials,
        "suite_successes": suite_successes,
        "suite_trials": suite_trials,
        "suite_success_rates": {
            suite: suite_successes[suite] / suite_trials[suite] for suite in SUITES
        },
        "tasks": [task_counts[key] for key in sorted(task_counts)],
    }


def paired_episode_analysis(reference_template: str, candidate_template: str) -> dict:
    gains = losses = same_success = same_failure = 0
    changed = []
    for seed in SEEDS:
        reference = json.loads(
            (RESULTS / reference_template.format(seed=seed) / "result.json").read_text(
                encoding="utf-8"
            )
        )
        candidate = json.loads(
            (RESULTS / candidate_template.format(seed=seed) / "result.json").read_text(
                encoding="utf-8"
            )
        )
        for suite in SUITES:
            for old_task, new_task in zip(
                reference[suite]["tasks"], candidate[suite]["tasks"], strict=True
            ):
                old = bool(old_task["successes"])
                new = bool(new_task["successes"])
                gains += int(new and not old)
                losses += int(old and not new)
                same_success += int(old and new)
                same_failure += int(not old and not new)
                if old != new:
                    changed.append(
                        {
                            "seed": seed,
                            "suite": suite,
                            "task_id": int(old_task["task_id"]),
                            "task_name": str(old_task["task_name"]),
                            "reference_success": old,
                            "candidate_success": new,
                        }
                    )
    discordant = gains + losses
    exact_p = 1.0
    if discordant:
        exact_p = min(
            1.0,
            2.0
            * sum(
                math.comb(discordant, value)
                for value in range(min(gains, losses) + 1)
            )
            / (2**discordant),
        )
    return {
        "gains": gains,
        "losses": losses,
        "net_gains": gains - losses,
        "same_success": same_success,
        "same_failure": same_failure,
        "discordant_pairs": discordant,
        "exact_mcnemar_two_sided_p": exact_p,
        "changed_episodes": changed,
    }


def main() -> None:
    baseline = summarize(
        "phase9_closedloop_action_route_w0p02_h776_seed{seed}_state0"
    )
    candidate = summarize("phase10_closedloop_phase9_minopen4_seed{seed}_state0")
    minopen24 = summarize("phase10_closedloop_phase9_minopen24_seed{seed}_state0")
    openloop = json.loads(
        (
            RESULTS
            / "phase9_four_suite_action_route_w0p02_h776_seed20260834"
            / "openloop_test512.json"
        ).read_text(encoding="utf-8")
    )
    training = json.loads(
        (
            RESULTS
            / "phase9_four_suite_action_route_w0p02_h776_seed20260834"
            / "result.json"
        ).read_text(encoding="utf-8")
    )
    paired = [
        candidate["runs"][index]["success_rate"]
        - baseline["runs"][index]["success_rate"]
        for index in range(len(SEEDS))
    ]
    output = {
        "schema": "sparseroute-wam.phase10-minopen4-multiseed.v1",
        "protocol": {
            "seeds": list(SEEDS),
            "suites": list(SUITES),
            "tasks_per_suite": 10,
            "trials_per_task": 1,
            "initial_state_index": 0,
        },
        "candidate": {
            "name": "phase9-action-route-w0p02-plus-minimum-open-calls-4",
            "minimum_open_calls": 4,
            "minimum_open_rule_source": {
                "split": "train_only",
                "train_demos": 1600,
                "minimum_observed_first_close_step": 24,
            },
            "additional_parameters": 0,
            "parameter_counts": openloop["parameter_counts"],
            "training_peak_gib": max(
                float(row["peak_gib"]) for row in training["memory"]
            ),
            **candidate,
        },
        "phase9_reference": baseline,
        "minopen24_ablation": minopen24,
        "paired_episode_analysis": paired_episode_analysis(
            "phase9_closedloop_action_route_w0p02_h776_seed{seed}_state0",
            "phase10_closedloop_phase9_minopen4_seed{seed}_state0",
        ),
        "paired_success_rate_differences": paired,
        "absolute_pooled_improvement": (
            candidate["pooled_success_rate"] - baseline["pooled_success_rate"]
        ),
        "relative_pooled_improvement": (
            candidate["pooled_success_rate"] / baseline["pooled_success_rate"] - 1.0
        ),
    }
    path = RESULTS / "phase10_minopen4_multiseed_summary.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    phase9_pareto = json.loads(
        (RESULTS / "phase9_four_suite_pareto.json").read_text(encoding="utf-8")
    )
    route_point = phase9_pareto["variants"]["action_route_w0p02"]
    minopen4_point = {
        **route_point,
        "closedloop_success_rate": candidate["pooled_success_rate"],
        "minimum_open_calls": 4,
        "additional_parameters": 0,
        "vs_action_route_success_rate_delta": (
            candidate["pooled_success_rate"] - baseline["pooled_success_rate"]
        ),
        "paired_episode_analysis": output["paired_episode_analysis"],
    }
    minopen24_point = {
        **route_point,
        "closedloop_success_rate": minopen24["pooled_success_rate"],
        "minimum_open_calls": 24,
        "additional_parameters": 0,
        "vs_action_route_success_rate_delta": (
            minopen24["pooled_success_rate"] - baseline["pooled_success_rate"]
        ),
    }
    pareto = {
        "schema": "sparseroute-wam.phase10-four-suite-pareto.v1",
        "variants": {
            **phase9_pareto["variants"],
            "action_route_w0p02_minopen4": minopen4_point,
            "action_route_w0p02_minopen24": minopen24_point,
        },
        "best_variant": "action_route_w0p02_minopen4",
    }
    (RESULTS / "phase10_four_suite_pareto.json").write_text(
        json.dumps(pareto, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
