# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch a vLLM OpenAI server subprocess for the A2 suite (GPU hosts only)."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from tests.a2_parity import budget


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(
    url: str, body: dict | None = None, timeout: float = 600.0
) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"{}")
        except Exception:
            return e.code, {}


@contextlib.contextmanager
def serve(
    python: str,
    args: list[str],
    log_path: Path,
    env: dict[str, str] | None = None,
    ready_timeout: float = 1800.0,
) -> Iterator[str]:
    """Start ``python -m vllm.entrypoints.openai.api_server`` and yield its base URL.

    ``python`` selects the interpreter, so the same code can launch the candidate build
    and the reference build (separate venvs) on the same GPU type.
    """
    budget.check()
    budget.require_idle()
    port = free_port()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    full_env = {**os.environ, "HF_HUB_OFFLINE": "1", **(env or {})}
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            [
                python,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                *args,
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=full_env,
            start_new_session=True,
        )
    base = f"http://127.0.0.1:{port}"

    def stop_server() -> None:
        """Stop the whole process group so the GPU is released."""
        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    with budget.interval(f"server:{log_path.name}", on_exhausted=stop_server):
        try:
            deadline = time.time() + ready_timeout
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        f"server exited early (rc={proc.returncode}); see {log_path}"
                    )
                try:
                    with urllib.request.urlopen(base + "/health", timeout=5):
                        break
                except Exception:
                    time.sleep(3)
            else:
                raise TimeoutError(
                    f"server not ready in {ready_timeout}s; see {log_path}"
                )
            yield base
        finally:
            stop_server()


def python_executable() -> str:
    return sys.executable
