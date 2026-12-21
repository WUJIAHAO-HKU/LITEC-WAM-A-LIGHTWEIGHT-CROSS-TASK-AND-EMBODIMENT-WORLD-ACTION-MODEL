#!/usr/bin/env python3
"""Convert successful train-seed teacher traces to EI-WAM latent-action demos."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image


RL_ROOT = Path("/root/blockdata/fruit-picking/project/果实采摘VLA/BenchMark/RLBench")
sys.path.insert(0, str(RL_ROOT / "controlvla_eval"))
import rlbench_action_adapter  # noqa: E402


def complete(path: Path, frames: int) -> bool:
    try:
        meta = json.loads((path / "metadata.json").read_text())
        return (int(meta["frames"]) == frames
                and np.load(path / "actions.npy", mmap_mode="r").shape == (frames, 7)
                and len(list((path / "head_images").glob("*.png"))) == frames
                and len(list((path / "left_wrist_images").glob("*.png"))) == frames)
    except (OSError, ValueError, KeyError):
        return False


def convert(source_root: Path, output_root: Path) -> dict:
    source = json.loads((source_root / "source.json").read_text())
    if source.get("schema") != "sparseroute-wam.rlbench-teacher-trainonly-trace.v1":
        raise ValueError(f"unexpected teacher source schema: {source_root}")
    if source.get("split") != "train" or not 730000 <= int(source["seed"]) <= 730063:
        raise ValueError(f"teacher trace is not from optimization split: {source_root}")
    if source.get("official_validation_used") or source.get("sealed_test_used"):
        raise ValueError(f"teacher trace used evaluation labels: {source_root}")
    if source.get("fixed_state_bank_used"):
        raise ValueError(f"teacher trace used a held-out fixed-state bank: {source_root}")
    if not source.get("teacher_success") or source.get("teacher_error") is not None:
        return {"source": str(source_root), "status": "excluded_unsuccessful"}
    task = str(source["task"])
    if task not in {"pick_and_lift", "slide_cabinet_open"}:
        raise ValueError(f"unexpected task: {task}")
    variation = 1 if task == "slide_cabinet_open" else 0
    seed = int(source["seed"])
    new_index = 6000 + seed - 730000
    output = output_root / f"{task}__variation{variation}__episode{new_index}"
    frames = int(source["teacher_steps"])
    trace_paths = sorted((source_root / "trace").glob("step_*.npz"))
    if len(trace_paths) != frames or int(source["trace_frames"]) != frames:
        raise ValueError(f"incomplete teacher trace: {source_root}")
    if complete(output, frames):
        return {"source": str(source_root), "status": "already_converted", "frames": frames}
    if output.exists():
        raise FileExistsError(f"incomplete destination needs inspection: {output}")

    actions, states, poses, front_images, wrist_images = [], [], [], [], []
    for expected_step, trace_path in enumerate(trace_paths, 1):
        match = re.fullmatch(r"step_(\d{4})\.npz", trace_path.name)
        if match is None or int(match.group(1)) != expected_step:
            raise ValueError(f"missing teacher step {expected_step}: {source_root}")
        with np.load(trace_path) as trace:
            front = np.asarray(trace["front_rgb"], dtype=np.uint8)
            wrist = np.asarray(trace["wrist_rgb"], dtype=np.uint8)
            pose = np.asarray(trace["ee_pose"], dtype=np.float32).reshape(-1)
            state = np.asarray(trace["qpos"], dtype=np.float32).reshape(-1)
            request = np.asarray(trace["requested_action"], dtype=np.float32).reshape(-1)
        if front.shape != (64, 64, 3) or wrist.shape != (64, 64, 3):
            raise ValueError(f"unexpected teacher RGB shape: {trace_path}")
        if pose.shape != (7,) or state.shape != (8,) or request.shape != (8,):
            raise ValueError(f"unexpected teacher proprio/action shape: {trace_path}")
        action = rlbench_action_adapter.absolute_action_to_latent(request, pose)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"invalid teacher latent action: {trace_path}")
        actions.append(action.astype(np.float32))
        states.append(state)
        poses.append(pose)
        front_images.append(front)
        wrist_images.append(wrist)

    output.mkdir(parents=True)
    for folder, images in (("head_images", front_images),
                           ("left_wrist_images", wrist_images)):
        destination = output / folder
        destination.mkdir()
        for frame_index, image in enumerate(images):
            Image.fromarray(image, mode="RGB").save(destination / f"{frame_index:06d}.png")
    np.save(output / "actions.npy", np.stack(actions))
    np.save(output / "qpos.npy", np.stack(states))
    np.save(output / "ee_pose.npy", np.stack(poses))
    metadata = {
        "schema": "sparseroute-wam.rlbench-teacher-distillation-demo.v1",
        "task": task,
        "task_name": task,
        "variation": variation,
        "episode_index": new_index,
        "native_episode": f"episode{new_index}",
        "origin_train_episode_index": seed - 730000,
        "origin_train_seed": seed,
        "split": "train",
        "frames": frames,
        "min_training_timestep": 0,
        "action_representation": "eiwam_latent7",
        "smoke_test_representative": False,
        "teacher_final_success": True,
        "teacher_wrapper": source["teacher_wrapper"],
        "teacher_adapter_sha256": source["teacher_adapter_sha256"],
        "source_trace": str(source_root.resolve()),
        "teacher_point_cloud_used": True,
        "student_point_cloud_input": False,
        "student_inference_uses_teacher": False,
        "official_validation_used": False,
        "sealed_test_used": False,
        "fixed_state_bank_used": False,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return {"source": str(source_root), "status": "converted", "frames": frames,
            "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    roots = sorted(path.parent for path in args.results_root.glob(
        "phase16*_teacher_trainonly_*/source.json"
    ))
    if not roots:
        raise ValueError("no finished teacher traces found")
    reports = [convert(root, args.output_root) for root in roots]
    print(json.dumps({"sources": len(reports), "reports": reports}))


if __name__ == "__main__":
    main()
