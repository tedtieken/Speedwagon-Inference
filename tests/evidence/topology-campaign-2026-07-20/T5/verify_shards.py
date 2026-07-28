#!/usr/bin/env python3
"""Verify a v2 split manifest and every expert-shard SHA-256."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import time
from pathlib import Path

import yaml


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    root = args.manifest.parent
    manifest_sha = file_sha256(args.manifest)
    sidecar = args.manifest.with_suffix(args.manifest.suffix + ".sha256").read_text().strip()
    if manifest_sha != sidecar.removeprefix("sha256:"):
        raise RuntimeError(f"manifest digest mismatch: {manifest_sha} != {sidecar}")
    data = yaml.safe_load(args.manifest.read_text())
    started = time.time()

    def check(shard: dict) -> dict:
        path = root / shard["path"]
        actual_size = path.stat().st_size
        actual_sha = file_sha256(path)
        return {
            "path": shard["path"],
            "size_ok": actual_size == int(shard["size_bytes"]),
            "sha256_ok": actual_sha == shard["sha256"],
        }

    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        results = list(executor.map(check, data["shards"], chunksize=16))
    bad = [result for result in results if not result["size_ok"] or not result["sha256_ok"]]
    print(
        json.dumps(
            {
                "manifest_sha256": manifest_sha,
                "verified": len(results),
                "mismatches": len(bad),
                "elapsed_seconds": time.time() - started,
                "first_mismatches": bad[:20],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
