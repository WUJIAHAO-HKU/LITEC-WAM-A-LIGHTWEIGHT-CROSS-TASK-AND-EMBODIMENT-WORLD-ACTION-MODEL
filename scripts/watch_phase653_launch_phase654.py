#!/usr/bin/env python3
"""Gate ToiletSeatUp action-head variants and launch the accepted MT15 replay."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TASK = "toilet_seat_up"
VARIANTS = ("early", "terminal", "dual", "stall")
TRAINED = ROOT / "results/phase653_rlbench_toilet_up_point_route/selected/summary.json"
KEYPOSE_READY = ROOT / "results/keypose_router_v2.ready.json"
OPEN_DECISION = ROOT / "results/phase642_rlbench_open_fridge_progress_recovery_calibration/decision.json"
PLUG_DECISION = ROOT / "results/phase646_rlbench_plug_point_route_recovery_calibration/decision.json"
PUT_DECISION = ROOT / "results/phase650_rlbench_put_point_route_phase_selection/decision.json"
BASELINE = ROOT / "results/phase626_rlbench_strict_composite_v8"
SELECTION = ROOT / "results/phase654_rlbench_toilet_up_point_route_selection"
HELDOUT_ROOT = ROOT / "results/phase655_rlbench_toilet_up_point_route_heldout"
FULL = ROOT / "results/phase656_rlbench_strict_composite_v16"
ADAPTER = ROOT / "results/phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
CONFIGS = {
    "early": {"window": 2, "threshold": 1.0, "min_step": 28,
              "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "terminal": {"window": 2, "threshold": 1.0, "min_step": 40,
                 "horizon": 8, "cooldown": 400, "max_triggers": 1},
    "dual": {"window": 2, "threshold": 1.0, "min_step": 28,
             "horizon": 4, "cooldown": 12, "max_triggers": 2},
    "stall": {"window": 12, "threshold": 0.0081, "min_step": 40,
              "horizon": 4, "cooldown": 20, "max_triggers": 3},
}
for _config in CONFIGS.values():
    _config.update({"limit_scale": 1.0, "action_scale": 1.0,
                    "progress_max_advance": 0.15})


def wait_json(path: Path) -> dict:
    while True:
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            time.sleep(20)


def metrics(summary: dict) -> tuple[int, int]:
    row = summary["per_task"][TASK]
    return int(row["successes"]), int(row["errors"])


def runtime_valid(summary: dict) -> bool:
    """Reject summaries produced before gripper-horizon resampling existed."""
    error_types = summary["per_task"][TASK].get("error_types", {})
    return not any(
        "gripper sequence must match execution horizon" in str(error)
        for error in error_types
    )


def baseline_metrics(seed_start: int, seed_end: int) -> tuple[int, int]:
    successes = errors = 0
    for seed in range(seed_start, seed_end):
        path = BASELINE / "closed_loop_gate" / f"{TASK}_seed{seed}" / f"{TASK}.json"
        rollout = json.loads(path.read_text())["rollouts"][0]
        successes += int(bool(rollout["success"]))
        errors += int(rollout.get("error") is not None)
    return successes, errors


def run(script: str, out: Path, port: int, display: int, variant: str) -> int:
    out.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PHASE654_VARIANT"] = variant
    command = [sys.executable, "-u", str(ROOT / "scripts" / script),
               "--adapter", str(ADAPTER), "--out", str(out), "--parallel", "4",
               "--port-base", str(port), "--display-base", str(display)]
    with (out / "launcher.log").open("ab", buffering=0) as log:
        return subprocess.run(command, cwd=ROOT, env=environment, stdout=log,
                              stderr=subprocess.STDOUT, check=False).returncode


def write_decision(payload: dict) -> None:
    SELECTION.mkdir(parents=True, exist_ok=True)
    target = SELECTION / "decision.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, target)


def main() -> None:
    wait_json(TRAINED)
    wait_json(KEYPOSE_READY)
    # Plug/Put use the same simulator pool; finish their 4+4 gates first.
    plug_decision = wait_json(PLUG_DECISION)
    put_decision = wait_json(PUT_DECISION)
    summaries = {}
    for index, variant in enumerate(VARIANTS):
        out = ROOT / f"results/phase654_rlbench_toilet_up_point_route_{variant}_calibration"
        if (out / "summary.json").is_file():
            existing = wait_json(out / "summary.json")
            if runtime_valid(existing):
                summaries[variant] = existing
                continue
            backup = out.with_name(out.name + "_invalid_runtime")
            suffix = 1
            while backup.exists():
                backup = out.with_name(out.name + f"_invalid_runtime_{suffix}")
                suffix += 1
            os.replace(out, backup)
        while not (out / "summary.json").is_file():
            rc = run(
                "run_phase654_rlbench_toilet_up_point_route_calibration.py",
                out, 48100 + 100 * index, 6600 + 10 * index, variant,
            )
            if rc != 0:
                time.sleep(30)
        summaries[variant] = wait_json(out / "summary.json")
    scores = {variant: metrics(summary) for variant, summary in summaries.items()}
    bs, be = baseline_metrics(730072, 730076)
    selected = max(VARIANTS, key=lambda v: (scores[v][0], -scores[v][1], -VARIANTS.index(v)))
    cs, ce = scores[selected]
    if cs <= bs or ce > be:
        write_decision({"accepted": False, "reason": "no_strict_calibration_improvement",
                        "calibration": {"candidates": scores,
                                        "baseline_successes": bs, "baseline_errors": be},
                        "selected_variant": selected, "selected_config": CONFIGS[selected],
                        "heldout_run": False, "official_validation_used": False,
                        "sealed_test_used": False})
        return
    heldout = HELDOUT_ROOT / selected
    if not (heldout / "summary.json").is_file():
        rc = run("run_phase655_rlbench_toilet_up_point_route_heldout.py",
                 heldout, 48500, 6650, selected)
        if rc != 0:
            write_decision({"accepted": False, "reason": "heldout_execution_failed",
                            "selected_variant": selected, "selected_config": CONFIGS[selected],
                            "returncode": rc, "official_validation_used": False,
                            "sealed_test_used": False})
            return
    heldout_summary = wait_json(heldout / "summary.json")
    hs, he = metrics(heldout_summary)
    bhs, bhe = baseline_metrics(730076, 730080)
    accepted = cs + hs > bs + bhs and ce + he <= be + bhe
    write_decision({"accepted": accepted,
                    "reason": "strict_eight_seed_improvement" if accepted
                              else "no_strict_eight_seed_improvement",
                    "selected_variant": selected, "selected_config": CONFIGS[selected],
                    "calibration": {"candidates": scores,
                                    "candidate_successes": cs, "candidate_errors": ce,
                                    "baseline_successes": bs, "baseline_errors": be},
                    "heldout": {"candidate_successes": hs, "candidate_errors": he,
                                "baseline_successes": bhs, "baseline_errors": bhe},
                    "combined": {"candidate_successes": cs + hs,
                                 "candidate_errors": ce + he,
                                 "baseline_successes": bs + bhs,
                                 "baseline_errors": be + bhe},
                    "heldout_run": True, "official_validation_used": False,
                    "sealed_test_used": False})
    if not accepted:
        return
    open_accepted = wait_json(OPEN_DECISION).get("accepted", False)
    if put_decision.get("accepted", False):
        current = ROOT / "results/phase652_rlbench_strict_composite_v15"
    elif plug_decision.get("accepted", False):
        current = ROOT / "results/phase648_rlbench_strict_composite_v14"
    elif open_accepted:
        current = ROOT / "results/phase644_rlbench_strict_composite_v13"
    else:
        current = ROOT / "results/phase636_rlbench_strict_composite_v11"
    wait_json(current / "summary.json")
    if (FULL / "summary.json").is_file():
        return
    rc = run("run_phase656_rlbench_strict_composite_v16.py", FULL, 48600, 6660, selected)
    (FULL / "launcher.returncode").write_text(f"{rc}\n")


if __name__ == "__main__":
    main()
