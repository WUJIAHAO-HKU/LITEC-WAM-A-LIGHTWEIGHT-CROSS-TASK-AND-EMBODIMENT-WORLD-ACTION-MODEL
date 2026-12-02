#!/usr/bin/env python3
"""Launch the unchanged pure EI-WAM policy plus train-only DAgger collector."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

import run_phase1425_rlbench_frame1_pure_wam_mt15_gate as aligned


runner = aligned.runner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode-start", type=int, required=True)
    parser.add_argument("--episode-end", type=int, required=True)
    parser.add_argument("--rollout-steps", type=int, choices=(10, 20, 30, 35, 40, 80, 120, 160, 200, 240), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--preserve-prefix-context", action="store_true")
    parser.add_argument("--point-route-checkpoint", type=Path, default=None)
    parser.add_argument("--point-route-horizon", type=int, choices=(1, 4), default=4)
    parser.add_argument("--point-route-action-scale", type=float, default=1.0)
    parser.add_argument("--point-route-close-distance-m", type=float, default=0.0)
    parser.add_argument("--point-route-close-latch", action="store_true")
    parser.add_argument("--point-cache-root", type=Path, default=None)
    parser.add_argument("--port", type=int, default=50510)
    parser.add_argument("--display", type=int, default=9908)
    parser.add_argument("--compute-threads", type=int, default=1)
    args = parser.parse_args()
    if not args.adapter.is_file() or not args.manifest.is_file():
        raise FileNotFoundError("adapter or manifest is missing")
    if args.point_route_checkpoint is not None:
        if not args.point_route_checkpoint.is_file():
            raise FileNotFoundError(args.point_route_checkpoint)
        if args.point_cache_root is None or not args.preserve_prefix_context:
            raise ValueError("point-route DAgger requires point cache and prefix context")
    if args.compute_threads < 1:
        raise ValueError("compute threads must be positive")
    args.run_root.mkdir(parents=True, exist_ok=True)
    policy_log = args.run_root / "policy.log"
    collector_log = args.run_root / "collector.log"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = f"{runner.ROOT / 'src'}:{runner.ROOT / 'scripts'}"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(args.compute_threads)
    policy = None
    collector = None
    with policy_log.open("wb", buffering=0) as policy_handle, collector_log.open("wb", buffering=0) as collector_handle:
        try:
            policy_command = aligned.policy_command(args.adapter.resolve(), args.port)
            if args.point_route_checkpoint is not None:
                policy_command.extend((
                    "--keypose-route-checkpoint", str(args.point_route_checkpoint.resolve()),
                    "--keypose-route-tasks", "pick_and_lift", "slide_cabinet_open",
                    "--keypose-route-window", "2", "--keypose-route-threshold", "1.0",
                    "--keypose-route-min-step", "2", "--keypose-route-horizon", str(args.point_route_horizon),
                    "--keypose-route-cooldown", "0", "--keypose-route-max-triggers", "0",
                    "--keypose-route-action-scale", str(args.point_route_action_scale),
                    "--point-route-close-distance-m", str(args.point_route_close_distance_m),
                ))
                if args.point_route_close_latch:
                    policy_command.append("--point-route-close-latch")
            policy = subprocess.Popen(
                policy_command,
                cwd=runner.ROOT, env=environment,
                stdout=policy_handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            runner.wait_ready([policy], [policy_log])
            q = shlex.quote
            command = [
                str(runner.SIM_PYTHON),
                str(runner.ROOT / "scripts/collect_rlbench_onpolicy_expert_recovery.py"),
                "--rlbench-root", str(runner.RL_ROOT),
                "--manifest", str(args.manifest.resolve()),
                "--task", args.task,
                "--episode-start", str(args.episode_start),
                "--episode-end", str(args.episode_end),
                "--rollout-steps", str(args.rollout_steps),
                "--adapter", str(args.adapter.resolve()),
                "--port", str(args.port),
                "--output-root", str(args.output_root),
            ]
            if args.preserve_prefix_context:
                command.extend((
                    "--preserve-prefix-context",
                    "--trace-root", str(args.run_root / "prefix_traces"),
                ))
            if args.point_cache_root is not None:
                command.extend(("--point-cache-root", str(args.point_cache_root)))
            shell = " && ".join((
                f"cd {q(str(runner.RL_ROOT))}",
                "source env/activate_rlbench.sh",
                f"bash env/start_xorg_headless.sh {args.display}",
                f"export DISPLAY=:{args.display}",
                f"export XDG_RUNTIME_DIR={q(str(runner.RL_ROOT / 'cache/xdg-runtime'))}",
                " ".join(q(part) for part in command),
            ))
            collector = subprocess.Popen(
                ["bash", "-lc", shell], cwd=runner.RL_ROOT,
                env=environment,
                stdout=collector_handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            returncode = collector.wait()
            if returncode:
                raise RuntimeError(f"collector exit {returncode}; see {collector_log}")
        finally:
            runner.terminate([process for process in (policy, collector) if process is not None])


if __name__ == "__main__":
    main()
