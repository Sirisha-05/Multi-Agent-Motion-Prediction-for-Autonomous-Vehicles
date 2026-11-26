"""Resumable, checksum-verified downloader for the approved Argoverse 2 subset.

Downloads the exact scenario Parquet files, map JSON files, and optional
official test annotation Parquet files listed in a manifest JSON, verifies
exact byte sizes, validates every Parquet/JSON file, and records SHA-256
checksums to ``download_checksums_sha256.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

BASE_URL = "https://argoverse.s3.amazonaws.com"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(
    key: str,
    dest: Path,
    expected_bytes: int,
    retries: int = 3,
) -> tuple[str, int, str, bool]:
    """Download *key* to *dest* atomically via .part file. Returns (rel, bytes, sha256, skipped)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        return str(dest), expected_bytes, _sha256_file(dest), True

    part = dest.with_suffix(dest.suffix + ".part")
    url = f"{BASE_URL}/{key}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(part, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 256)
            actual = part.stat().st_size
            if actual != expected_bytes:
                part.unlink(missing_ok=True)
                raise ValueError(f"Size mismatch for {key}: got {actual} B, expected {expected_bytes} B")
            os.replace(part, dest)
            return str(dest), actual, _sha256_file(dest), False
        except Exception as exc:
            last_err = exc
            part.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to download {key} after {retries} attempts: {last_err}")


def _validate_file(path: Path) -> None:
    if path.suffix == ".parquet":
        pq.read_table(path)
    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download approved Argoverse 2 subset with verification.")
    parser.add_argument("--manifest", default="configs/dataset/av2_proposed_manifest.json")
    parser.add_argument("--out-dir", default="D:/Personal/4-1/MOBI-05-RESEARCH/data/raw/argoverse2")
    parser.add_argument("--include-multi-test-annotations", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true", help="Verify manifest and disk space without downloading.")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    tasks: list[tuple[str, Path, int, str]] = []
    for entry in manifest["scenarios"]:
        sp = entry["official_split"]
        sid = entry["scenario_id"]
        pq_dest = out_dir / sp / sid / f"scenario_{sid}.parquet"
        mp_dest = out_dir / sp / sid / f"log_map_archive_{sid}.json"
        tasks.append((entry["parquet_key"], pq_dest, int(entry["parquet_bytes"]), sp))
        tasks.append((entry["map_json_key"], mp_dest, int(entry["map_json_bytes"]), sp))

    ta = manifest["test_annotations"]
    tasks.append((ta["focal_key"], out_dir / "av2_mf_focal_test_annotations.parquet", int(ta["focal_bytes"]), "test_annotations"))
    if args.include_multi_test_annotations:
        tasks.append((ta["multi_key"], out_dir / "av2_mf_multi_test_annotations.parquet", int(ta["multi_bytes"]), "test_annotations"))

    expected_total = sum(t[2] for t in tasks)
    print(f"[download_av2] Queued {len(tasks)} files ({expected_total:,} B / {expected_total / 1024**2:.2f} MiB) -> {out_dir}")

    if args.dry_run:
        existing = sum(1 for _, dest, exp, _ in tasks if dest.exists() and dest.stat().st_size == exp)
        drive_root = out_dir.anchor or str(out_dir)
        free_bytes = shutil.disk_usage(drive_root).free
        print(f"[download_av2] DRY-RUN: existing_valid={existing}/{len(tasks)}, to_download={len(tasks) - existing}")
        print(f"[download_av2] DRY-RUN: D: free={free_bytes / 1024**3:.2f} GiB (required={expected_total / 1024**3:.3f} GiB)")
        assert free_bytes > expected_total * 2, "Insufficient free disk space"
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    downloaded_bytes = 0
    skipped_count = 0
    t0 = time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        future_map = {
            ex.submit(_download_one, key, dest, exp): (key, dest, exp, split)
            for key, dest, exp, split in tasks
        }
        done_n = 0
        for fut in concurrent.futures.as_completed(future_map):
            key, dest, exp, split = future_map[fut]
            _, actual, sha, skipped = fut.result()
            _validate_file(dest)
            downloaded_bytes += actual
            if skipped:
                skipped_count += 1
            rel = str(dest.relative_to(out_dir)).replace("\\", "/")
            results[rel] = {
                "s3_key": key,
                "official_split": split,
                "bytes": actual,
                "sha256": sha,
            }
            done_n += 1
            if done_n % 500 == 0 or done_n == len(tasks):
                print(f"  Progress: {done_n}/{len(tasks)} files verified ({downloaded_bytes / 1024**2:.2f} MiB)")

    elapsed = time.perf_counter() - t0
    assert len(results) == len(tasks)
    assert downloaded_bytes == expected_total

    checksum_path = out_dir / "download_checksums_sha256.json"
    checksum_payload = {
        "manifest": str(manifest_path),
        "total_files": len(results),
        "total_bytes": downloaded_bytes,
        "skipped_existing": skipped_count,
        "files": dict(sorted(results.items())),
    }
    checksum_path.write_text(json.dumps(checksum_payload, indent=2), encoding="utf-8")

    usage = shutil.disk_usage(out_dir)
    print(f"\n[download_av2] COMPLETE in {elapsed:.1f}s")
    print(f"  Total files verified : {len(results)}")
    print(f"  Skipped (resumed)    : {skipped_count}")
    print(f"  Total bytes          : {downloaded_bytes:,} B ({downloaded_bytes / 1024**2:.2f} MiB)")
    print(f"  Checksums saved      : {checksum_path}")
    print(f"  D: drive free space  : {usage.free / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
