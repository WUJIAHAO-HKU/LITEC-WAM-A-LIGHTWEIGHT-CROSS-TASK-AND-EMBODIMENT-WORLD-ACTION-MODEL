#!/usr/bin/env python3
"""Build train-only contact-loss regrasp sequences from recovery pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_lerp_pose(left: np.ndarray, right: np.ndarray, alpha: float) -> np.ndarray:
    pose = (1.0 - alpha) * left + alpha * right
    q0 = np.asarray(left[3:7], dtype=np.float32)
    q1 = np.asarray(right[3:7], dtype=np.float32)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    pose[3:7] = (1.0 - alpha) * q0 + alpha * q1
    pose[3:7] /= max(float(np.linalg.norm(pose[3:7])), 1e-8)
    return pose.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--rlbench-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=8)
    args = parser.parse_args()
    if args.horizon != 8:
        raise ValueError("v4 regrasp uses the fixed eight-action contract")
    sys.path.insert(0, str(args.rlbench_root / "controlvla_eval"))
    import rlbench_action_adapter

    total_samples = 0
    total_regrasp = 0
    total_removed = 0
    for source_path in args.source_manifests:
        source = json.loads(source_path.read_text())
        if (
            source.get("schema") != "sparseroute-wam.rlbench-contact-recovery.v3"
            or source.get("source_split") != "train"
            or source.get("validation_data_used") is not False
            or source.get("test_data_used") is not False
        ):
            raise ValueError(f"unsafe or unsupported source: {source_path}")
        task = str(source["task"])
        destination = args.output_root / source_path.parent.name
        destination.mkdir(parents=True, exist_ok=True)
        records = []
        regrasp_count = 0
        removed_count = 0
        for record in source["episodes"]:
            episode_index = int(record["episode_index"])
            if episode_index > 63 or record.get("split") != "train":
                raise ValueError("v4 regrasp crossed the train-only boundary")
            with np.load(source_path.parent / record["payload"], allow_pickle=False) as z:
                payload = {key: np.asarray(z[key]) for key in z.files}
            trajectory_path = (
                args.trajectory_root / task / "variation0" / f"episode{episode_index}.npz"
            )
            with np.load(trajectory_path, allow_pickle=False) as trajectory:
                ee_pose = np.asarray(trajectory["ee_pose"], dtype=np.float32)
                gripper = np.asarray(trajectory["gripper"], dtype=np.float32)
            count = len(payload["target_latent"])
            sequences = np.zeros((count, args.horizon, 7), dtype=np.float32)
            regrasp_required = np.zeros(count, dtype=np.float32)
            revised_target_latent = np.asarray(payload["target_latent"], dtype=np.float32).copy()
            revised_target_absolute = np.asarray(payload["target_absolute"], dtype=np.float32).copy()
            invalid_frames: set[int] = set()
            for index in range(count):
                frame = int(payload["source_frame"][index])
                positive = bool(payload["recovery_required"][index] >= 0.5)
                current_pose = np.asarray(payload["robot_state"][index, -1, :7], dtype=np.float32)
                current_gripper = float(payload["robot_state"][index, -1, 7])
                target_pose = np.asarray(payload["target_absolute"][index, :7], dtype=np.float32)
                actions: list[np.ndarray] = []
                if positive and current_gripper < 0.5 and int(payload["phase_label"][index]) >= 1:
                    absolute_actions = [
                        np.concatenate((current_pose, [1.0])).astype(np.float32),
                        np.concatenate((normalized_lerp_pose(current_pose, target_pose, 1.0 / 3.0), [1.0])).astype(np.float32),
                        np.concatenate((normalized_lerp_pose(current_pose, target_pose, 2.0 / 3.0), [1.0])).astype(np.float32),
                        np.concatenate((target_pose, [1.0])).astype(np.float32),
                        np.concatenate((target_pose, [0.0])).astype(np.float32),
                    ]
                    for offset in range(1, 4):
                        route_index = min(frame + offset, len(ee_pose) - 1)
                        absolute_actions.append(
                            np.concatenate(
                                (ee_pose[route_index], [float(gripper[route_index] >= 0.5)])
                            ).astype(np.float32)
                        )
                    previous_pose = current_pose
                    for absolute in absolute_actions:
                        actions.append(
                            rlbench_action_adapter.absolute_action_to_latent(
                                absolute, previous_pose
                            )
                        )
                        previous_pose = absolute[:7]
                    regrasp_required[index] = 1.0
                    revised_target_latent[index] = actions[0]
                    revised_target_absolute[index] = absolute_actions[0]
                else:
                    actions.append(np.asarray(payload["target_latent"][index], dtype=np.float32))
                    previous_pose = target_pose
                    for offset in range(1, args.horizon):
                        route_index = min(frame + offset, len(ee_pose) - 1)
                        absolute = np.concatenate(
                            (ee_pose[route_index], [float(gripper[route_index] >= 0.5)])
                        ).astype(np.float32)
                        actions.append(
                            rlbench_action_adapter.absolute_action_to_latent(
                                absolute, previous_pose
                            )
                        )
                        previous_pose = absolute[:7]
                sequences[index] = np.asarray(actions, dtype=np.float32)
                if positive and (
                    float(np.abs(sequences[index, :, :3]).max()) > 0.040001
                    or float(np.abs(sequences[index, :, 3:6]).max()) > 0.150001
                ):
                    invalid_frames.add(frame)
            keep = np.asarray(
                [int(frame) not in invalid_frames for frame in payload["source_frame"]],
                dtype=bool,
            )
            removed_count += int((~keep).sum())
            regrasp_count += int(regrasp_required[keep].sum())
            payload = {key: np.asarray(value)[keep] for key, value in payload.items()}
            payload["target_latent"] = revised_target_latent[keep]
            payload["target_absolute"] = revised_target_absolute[keep]
            payload["target_recovery_sequence"] = sequences[keep]
            payload["recovery_sequence_valid"] = np.asarray(
                payload["recovery_required"] >= 0.5, dtype=np.float32
            )
            payload["regrasp_required"] = regrasp_required[keep]
            output = destination / record["payload"]
            np.savez_compressed(output, **payload)
            records.append(
                {
                    **record,
                    "sample_count": int(keep.sum()),
                    "payload": output.name,
                    "payload_sha256": sha256(output),
                }
            )
        sample_count = sum(int(record["sample_count"]) for record in records)
        artifact = {
            **source,
            "schema": "sparseroute-wam.rlbench-contact-regrasp.v4",
            "source_manifest": str(source_path.resolve()),
            "source_manifest_sha256": sha256(source_path),
            "episodes": records,
            "sample_count": sample_count,
            "contact_regrasp": {
                "horizon": args.horizon,
                "action_contract": "world_delta_xyz+relative_axis_angle+per_step_discrete_gripper",
                "sequence": "open, three-step return, close, three-step pull continuation",
                "regrasp_positive_samples": regrasp_count,
                "paired_samples_removed_for_action_bounds": removed_count,
                "uses_only_train_demonstrations": True,
            },
            "validation_data_used": False,
            "test_data_used": False,
        }
        manifest = destination / "manifest.json"
        manifest.write_text(json.dumps(artifact, indent=2) + "\n")
        print(json.dumps({"manifest": str(manifest), **artifact["contact_regrasp"]}), flush=True)
        total_samples += sample_count
        total_regrasp += regrasp_count
        total_removed += removed_count
    print(json.dumps({"samples": total_samples, "regrasp": total_regrasp, "removed": total_removed}), flush=True)


if __name__ == "__main__":
    main()
