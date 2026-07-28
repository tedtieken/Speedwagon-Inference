#!/usr/bin/env python3
"""Sample one Linux interface's byte counters at one-second intervals."""
from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path


def read_counter(root: Path, name: str) -> int:
    return int((root / "statistics" / name).read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("interface")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path("/sys/class/net") / args.interface
    previous = None
    with args.output.open("w", buffering=1) as stream:
        stream.write("timestamp,rx_bytes,tx_bytes,rx_bytes_per_s,tx_bytes_per_s\n")
        while True:
            now_mono = time.monotonic()
            rx = read_counter(root, "rx_bytes")
            tx = read_counter(root, "tx_bytes")
            if previous is None:
                rx_rate = tx_rate = 0.0
            else:
                old_mono, old_rx, old_tx = previous
                elapsed = now_mono - old_mono
                rx_rate = (rx - old_rx) / elapsed
                tx_rate = (tx - old_tx) / elapsed
            stamp = dt.datetime.now(dt.timezone.utc).isoformat()
            stream.write(f"{stamp},{rx},{tx},{rx_rate:.3f},{tx_rate:.3f}\n")
            previous = (now_mono, rx, tx)
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
