#!/usr/bin/env python3
"""Measure SSH download concurrency with bounded, read-only model-file slices."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


def probe(*, host: str, identity: Path, source: str, streams: int,
          mebibytes: int, timeout: float, stagger: float) -> dict:
    if streams < 1 or mebibytes < 1 or timeout <= 0 or stagger < 0:
        raise ValueError("Positive stream count, slice size and timeout; nonnegative stagger required")
    expected_bytes = mebibytes * 1024**2

    def download(index):
        time.sleep(index * stagger)
        command = ["ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                   "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
                   "-o", "ServerAliveCountMax=3", "-o", "Compression=no",
                   "-i", str(identity), host,
                   f"dd if={shlex.quote(source)} bs=1048576 skip={index * mebibytes} "
                   f"count={mebibytes} iflag=fullblock status=none"]
        started = time.monotonic()
        try:
            result = subprocess.run(command, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"stream": index, "state": "timeout", "bytes": 0,
                    "wall_seconds": time.monotonic() - started}
        complete = result.returncode == 0 and len(result.stdout) == expected_bytes
        return {"stream": index, "state": "complete" if complete else "failed",
                "bytes": len(result.stdout), "sha256": hashlib.sha256(result.stdout).hexdigest(),
                "wall_seconds": time.monotonic() - started, "returncode": result.returncode,
                "stderr": result.stderr.decode(errors="replace")[-1000:]}

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=streams) as executor:
        results = list(executor.map(download, range(streams)))
    seconds = time.monotonic() - started
    complete_bytes = sum(row["bytes"] for row in results if row["state"] == "complete")
    return {"streams": streams, "state": "complete" if all(row["state"] == "complete" for row in results) else "incomplete",
            "wall_seconds": seconds, "complete_bytes": complete_bytes,
            "aggregate_mebibytes_per_second": complete_bytes / 1024**2 / seconds,
            "downloads": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--levels", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--mebibytes", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--stagger", type=float, default=0.2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.identity.is_file():
        parser.error("SSH identity file is missing")
    report = {"host": args.host, "source": args.source, "mebibytes_per_stream": args.mebibytes,
              "timeout_seconds": args.timeout, "stagger_seconds": args.stagger,
              "wire_compression": False, "started_at_unix": time.time(), "levels": []}
    for streams in args.levels:
        result = probe(host=args.host, identity=args.identity, source=args.source, streams=streams,
                       mebibytes=args.mebibytes, timeout=args.timeout, stagger=args.stagger)
        report["levels"].append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".partial")
        temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        temporary.replace(args.output)


if __name__ == "__main__":
    main()
