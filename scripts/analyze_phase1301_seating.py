from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


ROOT = Path(
    "/root/blockdata1/eiwam_rlbench_results/"
    "phase1301_rlbench_plug_prong_alignment_train"
)


def first_existing(z: np.lib.npyio.NpzFile, names: tuple[str, ...]):
    for name in names:
        if name in z.files:
            return np.asarray(z[name])
    return None


def main() -> None:
    paths = sorted(glob.glob(str(ROOT / "shard_*" / "episode_*.npz")))
    print("files", len(paths))
    if not paths:
        return

    with np.load(paths[0], allow_pickle=True) as z:
        print("keys", json.dumps(z.files))

    rows: list[dict[str, object]] = []
    for path in paths:
        with np.load(path, allow_pickle=True) as z:
            success = first_existing(
                z,
                (
                    "exact_replay_success",
                    "success",
                    "episode_success",
                    "task_success",
                ),
            )
            success_flag = bool(np.asarray(success).reshape(-1)[-1]) if success is not None else False
            if not success_flag:
                continue

            detected = first_existing(
                z,
                (
                    "prong_detected",
                    "prong_sensor_detected",
                    "plug_prong_detected",
                    "detected",
                ),
            )
            frames_to_release = first_existing(
                z, ("frames_to_release", "plug_frames_to_release")
            )
            ee_pose = first_existing(z, ("ee_pose", "gripper_pose", "tip_pose"))
            holes = first_existing(
                z, ("hole_positions", "socket_hole_positions", "plug_hole_positions")
            )
            prongs = first_existing(
                z, ("prong_positions", "plug_prong_positions")
            )

            if detected is None or frames_to_release is None or ee_pose is None:
                continue
            detected = np.asarray(detected)
            if detected.ndim == 1:
                both = detected.astype(bool)
            else:
                both = detected.astype(bool).all(axis=-1)
            contact_indices = np.flatnonzero(both)
            release_indices = np.flatnonzero(np.asarray(frames_to_release).reshape(-1) <= 0)
            if not len(contact_indices) or not len(release_indices):
                continue
            first_contact = int(contact_indices[0])
            release_after = release_indices[release_indices >= first_contact]
            if not len(release_after):
                continue
            release = int(release_after[0])
            ee_delta = np.asarray(ee_pose[release, :3] - ee_pose[first_contact, :3], dtype=float)
            row: dict[str, object] = {
                "episode": Path(path).stem,
                "first_contact": first_contact,
                "release": release,
                "frames": release - first_contact,
                "ee_delta": ee_delta,
                "ee_norm": float(np.linalg.norm(ee_delta)),
                "contact_frames_until_release": int(both[first_contact : release + 1].sum()),
                "contact_at_release": bool(both[release]),
            }
            run = 0
            longest_run = 0
            for value in both[first_contact : release + 1]:
                run = run + 1 if bool(value) else 0
                longest_run = max(longest_run, run)
            row["longest_contact_run_until_release"] = longest_run
            if holes is not None and prongs is not None:
                residual = np.asarray(holes, dtype=float).mean(axis=-2) - np.asarray(
                    prongs, dtype=float
                ).mean(axis=-2)
                seat_delta = residual[first_contact] - residual[release]
                row["seat_delta"] = seat_delta
                row["seat_norm"] = float(np.linalg.norm(seat_delta))
                row["residual_contact"] = residual[first_contact]
                row["residual_release"] = residual[release]
            rows.append(row)

    print("successful_contact_release_episodes", len(rows))
    if not rows:
        return

    def scalar_stats(key: str) -> dict[str, float]:
        values = np.asarray([r[key] for r in rows if key in r], dtype=float)
        return {
            "n": int(len(values)),
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p10": float(np.percentile(values, 10)),
            "p90": float(np.percentile(values, 90)),
            "min": float(values.min()),
            "max": float(values.max()),
        }

    def vector_stats(key: str) -> dict[str, list[float]]:
        values = np.stack([np.asarray(r[key], dtype=float) for r in rows if key in r])
        return {
            "median": np.median(values, axis=0).tolist(),
            "mean": np.mean(values, axis=0).tolist(),
            "p10": np.percentile(values, 10, axis=0).tolist(),
            "p90": np.percentile(values, 90, axis=0).tolist(),
        }

    report: dict[str, object] = {
        "frames_after_first_dual_contact": scalar_stats("frames"),
        "contact_frames_until_release": scalar_stats("contact_frames_until_release"),
        "longest_contact_run_until_release": scalar_stats(
            "longest_contact_run_until_release"
        ),
        "contact_at_release_fraction": float(
            np.mean([r["contact_at_release"] for r in rows])
        ),
        "ee_displacement_m": scalar_stats("ee_norm"),
        "ee_delta_xyz_m": vector_stats("ee_delta"),
    }
    if any("seat_norm" in r for r in rows):
        report.update(
            {
                "relative_seating_displacement_m": scalar_stats("seat_norm"),
                "relative_seating_delta_xyz_m": vector_stats("seat_delta"),
                "residual_at_first_contact_xyz_m": vector_stats("residual_contact"),
                "residual_at_release_xyz_m": vector_stats("residual_release"),
            }
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
