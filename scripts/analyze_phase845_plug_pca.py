#!/usr/bin/env python3
"""Compare action-neutral live Plug PCA frames with matched train routes."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np

from sparseroute_wam.models.rlbench_trajectory_route import (
    quaternion_rotation_matrix_xyzw,
)


ROOT = Path("/root/blockdata/SparseRoute-WAM-Paper")
TRAIN = json.loads((ROOT / "results/phase840_plug_train_terminal_pca.json").read_text())
BY_EPISODE = {int(row["episode"]): row for row in TRAIN["rows"]}
LOGS = ROOT / "results/phase845_rlbench_plug_pca_diagnostics/policy_logs"


for path in sorted(LOGS.glob("*.log")):
    text = path.read_text(errors="ignore")
    match = re.search(r"episode=episode(\d+)\.npz", text)
    if match is None:
        continue
    route = int(match.group(1))
    values = []
    marker = "[eiwam-rlbench] plug terminal rgbd "
    for line in text.splitlines():
        if marker not in line:
            continue
        try:
            payload = ast.literal_eval(line.split(marker, 1)[1])
        except (SyntaxError, ValueError):
            continue
        plug = payload.get("wrist", {}).get("plug", {})
        frame_world = plug.get("principal_frame_world")
        if (
            frame_world is None
            or float(payload.get("gripper", 1.0)) >= 0.5
            or float(plug.get("confidence", 0.0)) < 0.05
        ):
            continue
        rotation = quaternion_rotation_matrix_xyzw(
            np.asarray(payload["ee_pose"][3:7], dtype=np.float32)
        )
        live_local = rotation.T @ np.asarray(frame_world, dtype=np.float32)
        reference_local = np.asarray(BY_EPISODE[route]["axes_local"], dtype=np.float32)
        diagonal = np.abs(np.diag(live_local.T @ reference_local))
        angles = np.degrees(np.arccos(np.clip(diagonal, 0.0, 1.0)))
        values.append(
            {
                "policy_step": int(payload["policy_step"]),
                "confidence": float(plug["confidence"]),
                "axis_error_deg": angles.tolist(),
                "axis_error_sum_deg": float(angles.sum()),
            }
        )
    print(
        json.dumps(
            {
                "log": path.name,
                "route_episode": route,
                "valid_frames": len(values),
                "last": values[-1] if values else None,
                "best": (
                    min(values, key=lambda row: row["axis_error_sum_deg"])
                    if values
                    else None
                ),
            },
            sort_keys=True,
        )
    )
