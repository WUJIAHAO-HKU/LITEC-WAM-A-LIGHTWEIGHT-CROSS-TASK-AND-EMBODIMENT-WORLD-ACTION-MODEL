#!/usr/bin/env python3
"""Collect one composite-teacher trace on an optimization seed only.

The teacher is allowed solely to generate training targets. It is never part
of the proposed single-model inference path or a scored student rollout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ADAPTER = Path(
    "/root/blockdata/SparseRoute-WAM-Paper/results/"
    "phase508_rlbench_trainonly_nested_cv/seed_20260907/adapter_best.pt"
)
ADAPTER_SHA256 = "ac9a913a2d571df017e2a871644cda3b453538052c0f410b22265f844487cf63"
WRAPPERS = {
    "pick_and_lift": "run_phase1082_rlbench_pick_factorized_endpoint_gate8",
    "slide_cabinet_open": "run_phase1048_rlbench_slide_confirmed_release_gate",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(WRAPPERS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--display", type=int, required=True)
    args = parser.parse_args()
    if not 730000 <= args.seed <= 730063:
        raise ValueError("teacher trace may use optimization seeds 730000..730063 only")
    if not ADAPTER.is_file():
        raise FileNotFoundError(ADAPTER)
    import importlib

    wrapper = importlib.import_module(WRAPPERS[args.task])
    runner = wrapper.runner
    if args.task == "slide_cabinet_open":
        # The gate runner replays a held-out fixed-state bank that has no train
        # entries. Use the same official simulator seed directly on train split,
        # preserving the teacher's policy command but not the gate-only reset.
        import runpy

        clean = runpy.run_path(str(runner.__file__), run_name="train_only_eval_shell")
        runner.evaluation_shell = clean["evaluation_shell"]
    if runner.sha256(ADAPTER) != ADAPTER_SHA256:
        raise ValueError("teacher checkpoint changed")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"teacher output must be fresh: {out}")
    out.mkdir(parents=True, exist_ok=True)
    trace_dir = out / "trace"
    os.environ["EIWAM_RLBENCH_OBSERVATION_TRACE_DIR"] = str(trace_dir)
    os.environ["EIWAM_RLBENCH_OBSERVATION_TRACE_STRIDE"] = "1"
    runner.evaluate_batch([(args.task, args.seed)], 0, ADAPTER, out,
                          args.port, args.display)
    result_path = runner.result_path(out, args.task, args.seed)
    result = json.loads(result_path.read_text())
    rows = result.get("rollouts", [])
    if len(rows) != 1 or rows[0].get("seed") != args.seed:
        raise ValueError("teacher rollout is incomplete")
    report = {
        "schema": "sparseroute-wam.rlbench-teacher-trainonly-trace.v1",
        "task": args.task,
        "seed": args.seed,
        "split": "train",
        "teacher_wrapper": WRAPPERS[args.task],
        "teacher_adapter": str(ADAPTER),
        "teacher_adapter_sha256": ADAPTER_SHA256,
        "teacher_success": bool(rows[0]["success"]),
        "teacher_steps": int(rows[0]["steps"]),
        "teacher_error": rows[0].get("error"),
        "trace_frames": len(list(trace_dir.glob("step_*.npz"))),
        "official_validation_used": False,
        "sealed_test_used": False,
        "student_inference_uses_teacher": False,
        "fixed_state_bank_used": False,
    }
    (out / "source.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
