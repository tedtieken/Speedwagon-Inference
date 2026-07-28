#!/usr/bin/env python3
"""Copy a ghost head and restamp its baked swarm SHA-256 in place."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("swarm", type=Path)
    args = parser.parse_args()

    target = hashlib.sha256(args.swarm.read_bytes()).hexdigest()
    shutil.copyfile(args.source, args.destination)

    with args.destination.open("rb") as stream:
        prefix = stream.read(20_000_000)
    key_at = prefix.find(b"swarm_yaml_sha256")
    if key_at < 0:
        raise RuntimeError("swarm_yaml_sha256 key not found in first 20 MB")
    match = re.search(rb"[0-9a-f]{64}", prefix[key_at : key_at + 200])
    if match is None:
        raise RuntimeError("64-byte swarm digest not found after metadata key")
    offset = key_at + match.start()
    old = prefix[offset : offset + 64].decode("ascii")

    fd = os.open(args.destination, os.O_WRONLY)
    try:
        written = os.pwrite(fd, target.encode("ascii"), offset)
        if written != 64:
            raise RuntimeError(f"short pwrite: {written}")
        os.fsync(fd)
    finally:
        os.close(fd)

    with args.destination.open("rb") as stream:
        stream.seek(offset)
        verified = stream.read(64).decode("ascii")
    if verified != target:
        raise RuntimeError(f"restamp verify failed: {verified} != {target}")

    print(f"copy_source={args.source}")
    print(f"copy_destination={args.destination}")
    print(f"value_offset={offset}")
    print(f"old={old}")
    print(f"new={target}")
    print(f"verified={verified}")
    print(f"swarm_sha256={target}")
    print(f"head_sha256={sha256(args.destination)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
