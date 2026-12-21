#!/usr/bin/env python3
"""Stream a split ARX5 tar from Hugging Face and retain metadata + frozen features.

The official task archives are much larger than the available scratch space.
This reader concatenates the LFS parts without materialising them, verifies each
part while it is consumed, caches one episode at a time, and discards only its
temporary video copies after the cache file is atomically committed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from urllib.parse import quote

import cv2
import numpy as np
import requests
import torch

from precompute_arx5_visual_features import CAMERAS, encode_video
from train_eiwam_arx5 import build_backbone, file_sha256, load_torch


class ConcatenatedVerifiedParts:
    """A sequential file-like reader over verified, resumable HTTP parts."""

    def __init__(self, parts: list[dict], endpoint: str, repo_id: str) -> None:
        self.parts = parts
        self.endpoint = endpoint.rstrip("/")
        self.repo_id = repo_id
        self.index = 0
        self.offset = 0
        self.response: requests.Response | None = None
        self.hasher = hashlib.sha256()
        self.verified: list[dict] = []
        self.closed = False

    def readable(self) -> bool:
        return True

    def _url(self, path: str) -> str:
        return (
            f"{self.endpoint}/datasets/{self.repo_id}/resolve/main/"
            f"{quote(path, safe='/')}"
        )

    def _open(self) -> None:
        if self.index >= len(self.parts):
            return
        part = self.parts[self.index]
        headers = {"Accept-Encoding": "identity"}
        if self.offset:
            headers["Range"] = f"bytes={self.offset}-"
        last_error: Exception | None = None
        for attempt in range(8):
            try:
                response = requests.get(
                    self._url(part["path"]),
                    headers=headers,
                    stream=True,
                    allow_redirects=True,
                    timeout=(30, 180),
                )
                expected_status = 206 if self.offset else 200
                if response.status_code != expected_status:
                    raise RuntimeError(
                        f"HTTP {response.status_code} for {part['path']} "
                        f"at offset {self.offset}"
                    )
                response.raw.decode_content = False
                self.response = response
                return
            except Exception as error:  # network retries are intentionally broad
                last_error = error
                if self.response is not None:
                    self.response.close()
                    self.response = None
                time.sleep(min(2**attempt, 30))
        raise RuntimeError(f"unable to open {part['path']}") from last_error

    def _finish_part(self) -> None:
        part = self.parts[self.index]
        if self.offset != part["size"]:
            raise IOError(
                f"truncated {part['path']}: {self.offset} != {part['size']}"
            )
        digest = self.hasher.hexdigest()
        if digest != part["sha256"]:
            raise IOError(
                f"sha256 mismatch for {part['path']}: {digest} != {part['sha256']}"
            )
        self.verified.append(
            {"path": part["path"], "size": part["size"], "sha256": digest}
        )
        if self.response is not None:
            self.response.close()
        self.response = None
        self.index += 1
        self.offset = 0
        self.hasher = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        if self.closed or self.index >= len(self.parts):
            return b""
        if size is None or size < 0:
            chunks = []
            while True:
                chunk = self.read(8 * 1024 * 1024)
                if not chunk:
                    return b"".join(chunks)
                chunks.append(chunk)
        output = bytearray()
        while len(output) < size and self.index < len(self.parts):
            part = self.parts[self.index]
            if self.offset == part["size"]:
                self._finish_part()
                continue
            if self.response is None:
                self._open()
            wanted = min(size - len(output), part["size"] - self.offset)
            try:
                chunk = self.response.raw.read(wanted)  # type: ignore[union-attr]
            except Exception:
                self.response.close()  # type: ignore[union-attr]
                self.response = None
                self._open()
                continue
            if not chunk:
                self.response.close()  # type: ignore[union-attr]
                self.response = None
                if self.offset < part["size"]:
                    self._open()
                    continue
            output.extend(chunk)
            self.offset += len(chunk)
            self.hasher.update(chunk)
            if self.offset == part["size"]:
                self._finish_part()
        return bytes(output)

    def close(self) -> None:
        if self.response is not None:
            self.response.close()
        self.response = None
        self.closed = True


def list_parts(endpoint: str, repo_id: str, prefix: str) -> list[dict]:
    url = f"{endpoint.rstrip('/')}/api/datasets/{repo_id}/tree/main"
    response = requests.get(
        url,
        params={"recursive": "true", "expand": "true"},
        timeout=60,
    )
    response.raise_for_status()
    rows = []
    for item in response.json():
        path = item.get("path", "")
        if not path.startswith(prefix):
            continue
        lfs = item.get("lfs") or {}
        rows.append(
            {
                "path": path,
                "size": int(lfs.get("size", item["size"])),
                "sha256": lfs.get("oid"),
            }
        )
    rows.sort(key=lambda row: row["path"])
    if not rows or any(not row["sha256"] for row in rows):
        raise ValueError(f"no complete LFS part metadata for prefix {prefix}")
    expected = [f"{prefix}{index:04d}" for index in range(len(rows))]
    actual = [row["path"] for row in rows]
    if actual != expected:
        raise ValueError(f"non-contiguous parts: {actual}")
    return rows


def safe_relative(name: str, task: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe tar member: {name}")
    if not path.parts or path.parts[0] != task:
        raise ValueError(f"unexpected task root in tar member: {name}")
    return path


def atomic_copy(source: BinaryIO, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        shutil.copyfileobj(source, handle, length=8 * 1024 * 1024)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


def video_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(path)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if count <= 0:
        raise ValueError(f"invalid frame count for {path}")
    return count


@torch.no_grad()
def finalize_episode(
    episode: str,
    temporary_episode: Path,
    output_root: Path,
    task: str,
    model,
    device: torch.device,
    hidden: int,
    batch_size: int,
    image_size: int,
    frame_interval: int,
) -> int:
    video_paths = [
        temporary_episode / "videos" / f"{camera}_rgb.mp4" for camera in CAMERAS
    ]
    counts = [video_frame_count(path) for path in video_paths]
    if len(set(counts)) != 1:
        raise ValueError(f"camera frame mismatch for {episode}: {counts}")
    cached_frames = (counts[0] + frame_interval - 1) // frame_interval
    destination = output_root / task / f"{episode}.npy"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        existing = np.load(destination, mmap_mode="r")
        if existing.shape == (cached_frames, 3, hidden) and existing.dtype == np.float16:
            shutil.rmtree(temporary_episode)
            return cached_frames
    temporary = destination.with_suffix(f".{os.getpid()}.tmp.npy")
    mmap = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.float16,
        shape=(cached_frames, 3, hidden),
    )
    for camera_index, path in enumerate(video_paths):
        written = encode_video(
            path,
            mmap,
            camera_index,
            model,
            device,
            batch_size,
            image_size,
            frame_interval,
        )
        if written != cached_frames:
            raise ValueError(
                f"decoded frame mismatch for {episode}: {written} != {cached_frames}"
            )
    mmap.flush()
    del mmap
    os.replace(temporary, destination)
    shutil.rmtree(temporary_episode)
    return cached_frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--frame-interval", type=int, default=2)
    parser.add_argument(
        "--cache-workers",
        type=int,
        default=1,
        help="Overlap HTTP extraction and independent episode video decoders.",
    )
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    if args.cache_workers < 1:
        parser.error("--cache-workers must be positive")

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prefix = f"{args.task}.tar.part-"
    parts = list_parts(args.endpoint, args.repo_id, prefix)
    print(
        json.dumps(
            {
                "repo_id": args.repo_id,
                "task": args.task,
                "parts": parts,
                "total_bytes": sum(row["size"] for row in parts),
            },
            indent=2,
        ),
        flush=True,
    )
    if args.list_only:
        return

    checkpoint = load_torch(args.base_checkpoint)
    model = build_backbone(checkpoint)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    hidden = int(model.hidden)

    permanent_task = args.dataset_root / "raw" / args.task / args.task
    temporary_task = args.temp_root.resolve() / args.task
    args.temp_root.mkdir(parents=True, exist_ok=True)
    if temporary_task.exists():
        resolved = temporary_task.resolve()
        if resolved.parent != args.temp_root.resolve() or resolved.name != args.task:
            raise ValueError(f"refusing to clear unexpected temp path {resolved}")
        shutil.rmtree(resolved)
    temporary_task.mkdir(parents=True)

    episode_pattern = re.compile(
        rf"^{re.escape(args.task)}/data/(episode_[0-9]+)/(.+)$"
    )
    current_episode: str | None = None
    episodes = 0
    submitted_episodes = 0
    cached_frames = 0
    stopped_early = False
    started = time.perf_counter()
    stream = ConcatenatedVerifiedParts(parts, args.endpoint, args.repo_id)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=args.cache_workers)
    pending: set[concurrent.futures.Future] = set()

    def collect(block: bool) -> None:
        nonlocal episodes, cached_frames
        if not pending:
            return
        return_when = (
            concurrent.futures.FIRST_COMPLETED
            if block
            else concurrent.futures.FIRST_COMPLETED
        )
        timeout = None if block else 0
        done, _ = concurrent.futures.wait(
            pending,
            timeout=timeout,
            return_when=return_when,
        )
        for future in done:
            pending.remove(future)
            cached_frames += int(future.result())
            episodes += 1
            if episodes == 1 or episodes % 20 == 0:
                print(
                    json.dumps(
                        {
                            "episodes": episodes,
                            "submitted_episodes": submitted_episodes,
                            "cached_frames": cached_frames,
                            "verified_parts": len(stream.verified),
                            "elapsed_seconds": time.perf_counter() - started,
                        }
                    ),
                    flush=True,
                )

    def submit_episode(episode: str) -> None:
        nonlocal submitted_episodes
        pending.add(
            executor.submit(
                finalize_episode,
                episode,
                temporary_task / "data" / episode,
                args.output_root,
                args.task,
                model,
                device,
                hidden,
                args.batch_size,
                args.image_size,
                args.frame_interval,
            )
        )
        submitted_episodes += 1
        while len(pending) >= args.cache_workers * 2:
            collect(block=True)

    try:
        with tarfile.open(fileobj=stream, mode="r|") as archive:
            for member in archive:
                relative = safe_relative(member.name, args.task)
                if not member.isfile():
                    continue
                match = episode_pattern.match(member.name)
                if match:
                    episode, within_episode = match.groups()
                    if current_episode is not None and episode != current_episode:
                        submit_episode(current_episode)
                        collect(block=False)
                        if (
                            args.max_episodes is not None
                            and submitted_episodes >= args.max_episodes
                        ):
                            current_episode = None
                            stopped_early = True
                            break
                    current_episode = episode
                    source = archive.extractfile(member)
                    if source is None:
                        raise IOError(f"unable to read {member.name}")
                    if within_episode.startswith("videos/"):
                        destination = temporary_task / "data" / episode / within_episode
                        atomic_copy(source, destination)
                    else:
                        destination = permanent_task / "data" / episode / within_episode
                        atomic_copy(source, destination)
                else:
                    source = archive.extractfile(member)
                    if source is None:
                        raise IOError(f"unable to read {member.name}")
                    destination = permanent_task.joinpath(*relative.parts[1:])
                    atomic_copy(source, destination)
            else:
                if current_episode is not None:
                    submit_episode(current_episode)
        if not stopped_early:
            # tarfile stops at the end-of-archive marker. Consume any trailing
            # tar padding so the final split part is also size/hash verified.
            while stream.read(8 * 1024 * 1024):
                pass
        while pending:
            collect(block=True)
    finally:
        stream.close()
        executor.shutdown(wait=True)

    print(
        json.dumps(
            {
                "task": args.task,
                "episodes": episodes,
                "cache_workers": args.cache_workers,
                "cached_frames": cached_frames,
                "verified_parts": stream.verified,
                "complete_archive": len(stream.verified) == len(parts),
                "base_checkpoint_sha256": file_sha256(args.base_checkpoint),
                "wall_seconds": time.perf_counter() - started,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
