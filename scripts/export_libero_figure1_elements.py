#!/usr/bin/env python3
"""Extract unmodified frames from independently verified LIBERO success videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2


FRACTIONS = (0.12, 0.50, 0.88)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verified-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.verified_manifest.read_text())
    if payload.get("status") != "verified" or payload.get("count") != 4:
        raise ValueError("input is not the verified four-success LIBERO manifest")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    for record in payload["records"]:
        if record.get("success") is not True:
            raise ValueError("non-success record in source manifest")
        video = (args.verified_manifest.parent / record["video"]).resolve()
        capture = cv2.VideoCapture(str(video))
        if not capture.isOpened():
            raise RuntimeError(f"cannot decode source video: {video}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total < 3 or width != 512 or height != 512:
            raise ValueError(f"unexpected source video geometry: {video}")
        stem = f"{record['suite']}_task{record['task_id']}_trial{record['initial_state_index']}"
        for fraction in FRACTIONS:
            frame_index = min(total - 1, round((total - 1) * fraction))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            okay, frame = capture.read()
            if not okay or frame is None or frame.shape[:2] != (height, width):
                raise RuntimeError(f"cannot extract frame {frame_index} from {video}")
            destination = args.output_dir / f"{stem}_frame{frame_index:04d}.png"
            if not cv2.imwrite(str(destination), frame):
                raise RuntimeError(f"cannot write {destination}")
            exported.append({
                "file": destination.name, "source_video": str(video),
                "source_frame": frame_index, "source_frames": total,
                "task_name": record["task_name"],
                "suite": record["suite"], "task_id": record["task_id"],
                "initial_state_index": record["initial_state_index"],
                "source_episode_success": True,
                "render_resolution": [width, height],
                "pixels_modified_after_video_decode": False,
            })
        capture.release()
    (args.output_dir / "sources.json").write_text(
        json.dumps({"schema": "eiwam.figure1.real-libero-frames.v1",
                    "source_manifest": str(args.verified_manifest.resolve()),
                    "exports": exported}, indent=2) + "\n"
    )
    print(json.dumps({"exported": len(exported), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
