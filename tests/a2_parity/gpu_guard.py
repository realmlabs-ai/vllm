# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stop a run on a shared GPU box: total GPU memory above a limit, or a STOP file.

``python -P gpu_guard.py <pgid> <limit_mib> <stop_file> <log>`` polls ``nvidia-smi`` every
second; on the first breach it writes the reason to ``log`` and sends SIGTERM (SIGKILL
after 30 s) to process group ``pgid``. It touches nothing else. The service-side stops
(readyz, requests, identity) belong to the box owner, who ends the run with the STOP file.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    ).stdout.split()
    return max((int(float(x)) for x in out), default=0)


def breach(used: int, limit: int, stop_file: Path) -> str | None:
    if stop_file.exists():
        return f"stop file {stop_file} exists"
    return f"GPU used {used} MiB > limit {limit} MiB" if used > limit else None


def main(argv: list[str]) -> int:
    pgid, limit, stop, log = int(argv[0]), int(argv[1]), Path(argv[2]), Path(argv[3])
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return 0
        try:
            why = breach(used_mib(), limit, stop)
        except Exception as e:  # a missed sample only delays the next check
            why, _ = None, e
        if why:
            with open(log, "a") as f:
                f.write(f"{time.strftime('%FT%TZ', time.gmtime())} STOP {why}\n")
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(30)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            return 3
        time.sleep(1)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
