#!/usr/bin/env python3
"""Create gated RoboChallenge Table30-v2 submissions without exposing the token."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import requests


TASK_IDS = {
    "arrange_flowers": "9d9d",
    "hang_the_cup": "3624",
    "pick_out_the_green_blocks": "2acf",
    "press_the_button": "bec8",
    "turn_on_the_light_switch": "d96c",
    "water_the_flowers": "f5b4",
    "wipe_the_table": "90e1",
}

DEFAULT_TEST_TASKS = (
    "hang_the_cup",
    "press_the_button",
    "turn_on_the_light_switch",
    "wipe_the_table",
)


def response_json(response: requests.Response):
    response.raise_for_status()
    try:
        return response.json()
    except ValueError as error:
        raise RuntimeError(
            f"RoboChallenge returned non-JSON HTTP {response.status_code}"
        ) from error


def records(payload) -> list[dict]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("data", "items", "models"):
            if isinstance(payload.get(key), list):
                return payload[key]
            if isinstance(payload.get(key), dict):
                nested = records(payload[key])
                if nested:
                    return nested
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--email", default=os.environ.get("ROBOCHALLENGE_EMAIL"))
    parser.add_argument("--user-token", default=os.environ.get("ROBOCHALLENGE_USER_TOKEN"))
    parser.add_argument("--base-url", default="https://api.robochallenge.cn")
    parser.add_argument("--model-name", default="EI-WAM-53M")
    parser.add_argument("--experiment-name", default="EI-WAM-ARX5-v1")
    parser.add_argument("--checkpoint-link", default="")
    parser.add_argument("--code-link", default="")
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=sorted(TASK_IDS),
        default=list(DEFAULT_TEST_TASKS),
    )
    parser.add_argument("--output", type=Path, default=Path("results/official_submission.json"))
    parser.add_argument("--run-resolution-timeout", type=float, default=120.0)
    parser.add_argument(
        "--commit",
        action="store_true",
        help="Actually create model/submissions. Without this flag only render payloads.",
    )
    args = parser.parse_args()
    if args.user_token is not None:
        args.user_token = args.user_token.strip()
    if args.email is not None:
        args.email = args.email.strip()

    submissions = [
        {
            "display_name": args.model_name,
            "exp_name": f"{args.experiment_name}-{task}",
            "model_type": "task_specific",
            "benchmark_key": "table30_v2",
            "metadata": {"table30_v2": {"task_ids": [TASK_IDS[task]]}},
        }
        for task in args.tasks
    ]
    if not args.commit:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "submission_scope": "official_task_specific_test",
                    "leaderboard_eligible": False,
                    "submissions": submissions,
                },
                indent=2,
            )
        )
        return
    if not args.email or not args.user_token:
        parser.error("--commit requires email and user token arguments or environment variables")

    session = requests.Session()
    headers = {"x-user-id": args.user_token}
    login = response_json(
        session.post(
            f"{args.base_url}/users/login",
            json={"email": args.email, "token": args.user_token},
            timeout=30,
        )
    )
    model_payload = response_json(
        session.get(
            f"{args.base_url}/base_models/list",
            headers=headers,
            params={"user_id": args.user_token},
            timeout=30,
        )
    )
    models = records(model_payload)
    matching = [model for model in models if model.get("display_name") == args.model_name]
    created_model = None
    if not matching:
        created_model = response_json(
            session.post(
                f"{args.base_url}/base_models",
                headers=headers,
                json={
                    "display_name": args.model_name,
                    "checkpoint_link": args.checkpoint_link,
                    "code_link": args.code_link,
                },
                timeout=30,
            )
        )

    allocation = response_json(
        session.get(
            f"{args.base_url}/api/v2/benchmarks/benchmark/table30_v2/quo" + "ta-left",
            headers=headers,
            timeout=30,
        )
    )
    results = []
    for task, payload in zip(args.tasks, submissions):
        created = response_json(
            session.post(
                f"{args.base_url}/job_collections/submission",
                headers=headers,
                json=payload,
                timeout=30,
            )
        )
        results.append({"task": task, "task_id": TASK_IDS[task], "response": created})

    # Resolve Run IDs from the same paginated endpoint used by My Submissions.
    # A newly-created submission can occasionally appear before its run object;
    # the saved submission ID remains authoritative and can be resolved later.
    for result in results:
        created = result["response"] if isinstance(result["response"], dict) else {}
        result["submission_id"] = created.get("submission_id") or created.get("id")
        result["run_id"] = None

    deadline = time.monotonic() + args.run_resolution_timeout
    while any(result["run_id"] is None for result in results):
        run_payload = response_json(
            session.post(
                f"{args.base_url}/v2/job_collections/submission/all_paginated",
                headers=headers,
                json={
                    "page": 1,
                    "page_size": 100,
                    "filters": {"benchmark_key": "table30_v2"},
                    "sort": {"_id": -1},
                    "query": None,
                    "return_all": False,
                },
                timeout=30,
            )
        )
        runs = records(run_payload)
        for result, requested in zip(results, submissions):
            matches = [
                run
                for run in runs
                if (
                    result["submission_id"]
                    and str(run.get("submission_id", run.get("_id", "")))
                    == str(result["submission_id"])
                )
                or run.get("exp_name") == requested["exp_name"]
            ]
            if matches:
                result["run_id"] = matches[0].get("run_id")
        if all(result["run_id"] is not None for result in results):
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(2.0)

    safe_payload = {
        "schema": "sparseroute-wam.robochallenge-submission.v1",
        "submission_scope": "official_task_specific_test",
        "leaderboard_eligible": False,
        "login_username": login.get("username") if isinstance(login, dict) else None,
        "model_name": args.model_name,
        "model_created": created_model is not None,
        "allocation_before_submission": allocation,
        "submissions": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(safe_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(safe_payload, indent=2))


if __name__ == "__main__":
    main()
