# ruff: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stop the managed vLLM child of one MLS boot by process group (stdlib only).

MLS's supervisor starts the child in its own session and it outlives a SIGTERM to the service. The
child is found from its ``--port`` so that no other process is touched.
"""

from __future__ import annotations

import contextlib
import os
import signal
import time
from pathlib import Path

API_SERVER = "vllm.entrypoints.openai.api_server"


def child_pgids(port: str) -> set[int]:
    """Process groups of the vLLM api_server started with ``--port <port>``."""
    out = set()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if API_SERVER in argv and argv[argv.index("--port") + 1] == port:
                out.add(os.getpgid(int(d.name)))
        except (OSError, ValueError, IndexError, ProcessLookupError):
            continue
    return out


def group_alive(pgid: int) -> bool:
    """True if a live (not zombie) process is in group ``pgid``."""
    for d in Path("/proc").glob("[0-9]*"):
        try:
            fields = (d / "stat").read_text().rsplit(")", 1)[1].split()
        except OSError:
            continue
        if int(fields[2]) == pgid and fields[0] != "Z":
            return True
    return False


def stop_child(port: str, wait_s: float = 120.0) -> None:
    """SIGTERM the child's group, wait, SIGKILL what is left, and require the group to be gone."""
    for pgid in child_pgids(port):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.time() + wait_s
        while group_alive(pgid) and time.time() < deadline:
            time.sleep(0.5)
        if group_alive(pgid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            time.sleep(3)
        assert not group_alive(pgid), f"child group {pgid} (port {port}) did not stop"
