#!/usr/bin/env python3
"""Resume-safe sequential extraction of an official CALVIN ZIP over HTTP.

The 166 GiB D-to-D archive cannot coexist with its 166 GiB extracted tree on
the available volume. We inspect its central directory with HTTP Range, then
download its compressed bytes exactly once in archive order and stream every
CRC-checked member directly to an atomic destination file.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import sqlite3
import stat
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterator

import fsspec


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from stream_unzip import stream_unzip  # noqa: E402


SPECS = {
    "D": {
        "url": "http://calvin.cs.uni-freiburg.de/dataset/task_D_D.zip",
        "directory": "task_D_D",
    },
    "debug": {
        "url": "http://calvin.cs.uni-freiburg.de/dataset/calvin_debug_dataset.zip",
        "directory": "calvin_debug_dataset",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=sorted(SPECS), default="D")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--block-mib", type=int, default=8)
    parser.add_argument("--range-mib", type=int, default=64)
    parser.add_argument("--response-mib", type=int, default=256)
    parser.add_argument("--connections", type=int, default=4)
    parser.add_argument("--transport", choices=("sequential", "parallel"), default="sequential")
    parser.add_argument("--safety-margin-gib", type=float, default=20.0)
    return parser.parse_args()


def remote_identity(url: str) -> dict[str, str | int]:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
        if not length:
            raise RuntimeError("official server omitted Content-Length")
        return {
            "url": url,
            "content_length": int(length),
            "etag": str(response.headers.get("ETag", "")),
            "last_modified": str(response.headers.get("Last-Modified", "")),
        }


def validate_name(name: str, expected_root: str) -> list[str]:
    parts = name.split("/")
    if name.startswith("/") or not parts or any(part == ".." for part in parts):
        raise RuntimeError(f"unsafe archive member: {name!r}")
    if parts[0] != expected_root:
        raise RuntimeError(f"unexpected archive root: {name!r}")
    return parts


def validate_member(member: zipfile.ZipInfo, expected_root: str) -> None:
    validate_name(member.filename, expected_root)
    if stat.S_ISLNK(member.external_attr >> 16):
        raise RuntimeError(f"archive symlink rejected: {member.filename!r}")


def target_for(root: Path, name: str, expected_root: str) -> Path:
    return root.joinpath(*validate_name(name, expected_root))


def structurally_complete(target: Path) -> bool:
    required = [
        target / split / ".hydra" / "merged_config.yaml"
        for split in ("training", "validation")
    ] + [
        target / split / "lang_annotations" / "auto_lang_ann.npy"
        for split in ("training", "validation")
    ]
    has_npz = all(any((target / split).glob("*.npz")) for split in ("training", "validation"))
    return all(path.is_file() for path in required) and has_npz


def inspect_archive(url: str, dataset_name: str, block_mib: int) -> tuple[list[zipfile.ZipInfo], dict]:
    identity = remote_identity(url)
    with fsspec.open(
        url, "rb", block_size=block_mib * 1024 * 1024, cache_type="readahead"
    ) as remote:
        with zipfile.ZipFile(remote) as archive:
            members = archive.infolist()
    for member in members:
        validate_member(member, dataset_name)
    summary = {
        **identity,
        "member_count": len(members),
        "compressed_member_bytes": sum(member.compress_size for member in members),
        "uncompressed_bytes": sum(member.file_size for member in members),
    }
    return members, summary


def inspect_archive_with_retries(
    url: str, dataset_name: str, block_mib: int, attempts: int = 20
) -> tuple[list[zipfile.ZipInfo], dict]:
    """Read the remote central directory despite transient server throttling."""

    for attempt in range(1, attempts + 1):
        try:
            return inspect_archive(url, dataset_name, block_mib)
        except Exception as error:
            if attempt == attempts:
                raise
            delay = min(2 ** min(attempt - 1, 5), 30)
            print(
                json.dumps(
                    {
                        "status": "inspect_retry",
                        "attempt": attempt,
                        "attempt_limit": attempts,
                        "delay_seconds": delay,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def download_range(url: str, start: int, end: int) -> bytes:
    expected = end - start + 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    for attempt in range(20):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                status = int(getattr(response, "status", response.getcode()))
                content_range = str(response.headers.get("Content-Range", ""))
                if status != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
                    raise RuntimeError(
                        f"server misreported range {start}-{end}: status={status} "
                        f"Content-Range={content_range!r}"
                    )
                data = response.read(expected + 1)
            if len(data) != expected:
                raise RuntimeError(
                    f"range {start}-{end} returned {len(data)} bytes, expected {expected}"
                )
            return data
        except Exception:
            if attempt == 19:
                raise
            time.sleep(min(2 ** min(attempt, 5), 30))
    raise AssertionError("unreachable")


def http_chunks(
    url: str, total_bytes: int, chunk_bytes: int, connections: int
) -> Iterator[bytes]:
    """Parallel-fetch fixed ranges and yield them in exact archive order."""

    count = (total_bytes + chunk_bytes - 1) // chunk_bytes
    window = max(connections, 1)
    next_submit = 0
    next_yield = 0
    pending: dict[int, concurrent.futures.Future[bytes]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=connections) as executor:
        while next_yield < count:
            while next_submit < count and len(pending) < window:
                start = next_submit * chunk_bytes
                end = min(total_bytes - 1, start + chunk_bytes - 1)
                pending[next_submit] = executor.submit(download_range, url, start, end)
                next_submit += 1
            yield pending.pop(next_yield).result()
            next_yield += 1


def sequential_http_chunks(
    url: str, total_bytes: int, chunk_bytes: int, response_bytes: int
) -> Iterator[bytes]:
    """Yield ordered ranges, periodically reconnecting before server throttling."""

    position = 0
    failures = 0
    while position < total_bytes:
        response_end = min(total_bytes - 1, position + response_bytes - 1)
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={position}-{response_end}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                status = int(getattr(response, "status", response.getcode()))
                content_range = str(response.headers.get("Content-Range", ""))
                expected_prefix = f"bytes {position}-{response_end}/"
                if status != 206 or not content_range.startswith(expected_prefix):
                    raise RuntimeError(
                        f"server did not honor range at {position}: status={status} "
                        f"Content-Range={content_range!r}"
                    )
                while position <= response_end:
                    data = response.read(min(chunk_bytes, response_end - position + 1))
                    if not data:
                        break
                    position += len(data)
                    failures = 0
                    yield data
            if position != response_end + 1:
                raise ConnectionError(
                    f"HTTP range ended at {position}, expected {response_end + 1}"
                )
        except Exception:
            failures += 1
            if failures > 20:
                raise
            time.sleep(min(2 ** min(failures, 5), 30))


def load_completed(connection: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    return {
        name: (size, crc)
        for name, size, crc in connection.execute("SELECT name, size, crc FROM completed")
    }


def main() -> None:
    args = parse_args()
    if (
        args.block_mib < 1
        or args.range_mib < 1
        or args.response_mib < 1
        or args.connections < 1
    ):
        raise SystemExit(
            "--block-mib, --range-mib, --response-mib, and --connections must be positive"
        )
    spec = SPECS[args.split]
    url = str(spec["url"])
    dataset_name = str(spec["directory"])
    destination_root = args.destination.expanduser().resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    final_target = destination_root / dataset_name
    if final_target.exists():
        if structurally_complete(final_target):
            print(json.dumps({"status": "already_complete", "target": str(final_target)}))
            return
        raise RuntimeError(f"final target exists but is incomplete: {final_target}")

    opened_at = time.time()
    members, archive_summary = inspect_archive_with_retries(
        url, dataset_name, args.block_mib
    )
    metadata = {
        member.filename: (member.file_size, member.CRC, member.is_dir())
        for member in members
    }
    if len(metadata) != len(members):
        raise RuntimeError("archive contains duplicate member names")
    print(json.dumps({
        "status": "inspected",
        "summary": archive_summary,
        "elapsed_seconds": time.time() - opened_at,
    }, sort_keys=True), flush=True)
    if args.inspect_only:
        return

    staging = destination_root / f".stream_extracting_{dataset_name}"
    staging.mkdir(parents=True, exist_ok=True)
    identity_path = staging / "remote_identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != archive_summary:
            raise RuntimeError("remote archive identity changed since the partial extraction")
    else:
        identity_path.write_text(json.dumps(archive_summary, indent=2, sort_keys=True) + "\n")

    connection = sqlite3.connect(staging / "progress.sqlite3")
    connection.execute(
        "CREATE TABLE IF NOT EXISTS completed ("
        "name TEXT PRIMARY KEY, size INTEGER NOT NULL, crc INTEGER NOT NULL)"
    )
    connection.commit()
    completed = load_completed(connection)
    outstanding_bytes = 0
    for member in members:
        if member.is_dir():
            continue
        target = target_for(staging, member.filename, dataset_name)
        if target.is_symlink():
            raise RuntimeError(f"existing extraction symlink rejected: {target}")
        complete = (
            completed.get(member.filename) == (member.file_size, member.CRC)
            and target.is_file()
            and target.stat().st_size == member.file_size
        )
        if not complete:
            outstanding_bytes += member.file_size
    free_bytes = shutil.disk_usage(destination_root).free
    required_bytes = outstanding_bytes + int(args.safety_margin_gib * 1024 ** 3)
    if free_bytes < required_bytes:
        raise RuntimeError(
            f"insufficient free space: free={free_bytes}, outstanding={outstanding_bytes}, "
            f"margin_gib={args.safety_margin_gib}"
        )

    extracted = skipped = bytes_written = members_seen = 0
    last_report = time.time()
    if args.transport == "parallel":
        source_chunks = http_chunks(
            url,
            int(archive_summary["content_length"]),
            args.range_mib * 1024 * 1024,
            args.connections,
        )
    else:
        source_chunks = sequential_http_chunks(
            url,
            int(archive_summary["content_length"]),
            args.block_mib * 1024 * 1024,
            args.response_mib * 1024 * 1024,
        )
    for raw_name, reported_size, decompressed_chunks in stream_unzip(
        source_chunks, chunk_size=args.block_mib * 1024 * 1024, allow_zip64=True
    ):
        name = raw_name.decode("utf-8", errors="strict")
        members_seen += 1
        if name not in metadata:
            raise RuntimeError(f"streamed member absent from central directory: {name!r}")
        expected_size, expected_crc, is_directory = metadata[name]
        if int(reported_size) != expected_size:
            raise RuntimeError(f"streamed size mismatch for {name!r}")
        target = target_for(staging, name, dataset_name)
        if is_directory:
            target.mkdir(parents=True, exist_ok=True)
            for chunk in decompressed_chunks:
                if chunk:
                    raise RuntimeError(f"directory yielded data: {name!r}")
            continue
        if target.is_symlink():
            raise RuntimeError(f"existing extraction symlink rejected: {target}")
        prior = completed.get(name)
        complete = (
            prior == (expected_size, expected_crc)
            and target.is_file()
            and target.stat().st_size == expected_size
        )
        if complete:
            for _ in decompressed_chunks:
                pass
            skipped += 1
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".partial")
            temporary.unlink(missing_ok=True)
            written = 0
            with temporary.open("wb") as output:
                for chunk in decompressed_chunks:
                    output.write(chunk)
                    written += len(chunk)
            if written != expected_size or temporary.stat().st_size != expected_size:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(f"extracted size mismatch: {name!r}")
            os.replace(temporary, target)
            connection.execute(
                "INSERT OR REPLACE INTO completed(name, size, crc) VALUES (?, ?, ?)",
                (name, expected_size, expected_crc),
            )
            completed[name] = (expected_size, expected_crc)
            extracted += 1
            bytes_written += expected_size
            if extracted % 1000 == 0:
                connection.commit()
        now = time.time()
        if now - last_report >= 30:
            connection.commit()
            print(json.dumps({
                "status": "extracting",
                "members_seen": members_seen,
                "member_count": len(members),
                "extracted_this_run": extracted,
                "skipped_verified": skipped,
                "bytes_written_this_run": bytes_written,
                "elapsed_seconds": now - opened_at,
            }, sort_keys=True), flush=True)
            last_report = now
    connection.commit()
    connection.close()
    if members_seen != len(members):
        raise RuntimeError(f"stream ended after {members_seen}/{len(members)} members")

    staged_target = staging / dataset_name
    if not structurally_complete(staged_target):
        raise RuntimeError(f"stream extraction finished but dataset structure is incomplete: {staged_target}")
    os.replace(staged_target, final_target)
    shutil.rmtree(staging)
    print(json.dumps({
        "status": "complete",
        "target": str(final_target),
        "member_count": len(members),
        "uncompressed_bytes": archive_summary["uncompressed_bytes"],
        "elapsed_seconds": time.time() - opened_at,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
