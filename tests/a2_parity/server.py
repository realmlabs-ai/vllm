# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch a vLLM OpenAI server subprocess for the A2 suite (GPU hosts only)."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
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

SAMPLER_FLASHINFER = "0"  # recorded in the run receipt as sampler_mode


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
    # PYTHONSAFEPATH also covers the server's own subprocesses (the registry inspects
    # architectures with ``python -m``), which -P on this command line does not
    full_env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "PYTHONSAFEPATH": "1",
        # same sampler for both arms (ruling 2026-12-08): FlashInfer sampling off and
        # no ninja on any arm's PATH, so neither arm JIT-builds with the host nvcc
        "VLLM_USE_FLASHINFER_SAMPLER": SAMPLER_FLASHINFER,
        **(env or {}),
    }
    argv = [
        python,
        "-P",  # keep the working directory (the candidate tree) off sys.path
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *args,
        # shared-box sizing (--gpu-memory-utilization, --max-num-seqs ...); later flags win
        *shlex.split(os.environ.get("A2_SERVER_EXTRA_ARGS", "")),
    ]
    log_path.with_name(log_path.name + ".cmdline.json").write_text(json.dumps(argv))
    with open(log_path, "wb") as log:
        proc = subprocess.Popen(
            argv,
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
            _record_identity(args, log_path, full_env)
            yield base
        finally:
            stop_server()


def python_executable() -> str:
    return sys.executable


def child_flags(log_path: Path) -> tuple[list[str], bool]:
    """Sorted graph-safe keys and whether the steering ranking flag is present, from the
    command line ``serve`` recorded for ``log_path``."""
    argv = json.loads(log_path.with_name(log_path.name + ".cmdline.json").read_text())
    keys = [
        argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--capture-graphsafe-key"
    ]
    return sorted(keys), "--neuron-steering-ranking" in argv


def assert_child_flags(log_path: Path, keys: str, steering: bool) -> None:
    """The child carries exactly the comma list ``keys`` (repeats kept) and the steering
    flag iff ``steering``."""
    want = sorted(k for k in keys.split(",") if k)
    got = child_flags(log_path)
    assert got == (want, steering), (
        f"{log_path.name}: child flags {got[0]} steering={got[1]}, "
        f"required {want} steering={steering}"
    )


def _record_identity(args: list[str], log_path: Path, env: dict[str, str]) -> None:
    """Write ``<log>.identity.json``; fail if prefix caching resolved against the flag.

    A boot in another configuration than requested is invalid, not reportable.
    """
    from tests.a2_parity import logparse

    ident = logparse.startup_identity(log_path)
    for flag, want in (
        ("--enable-prefix-caching", True),
        ("--no-enable-prefix-caching", False),
    ):
        if flag in args and ident["enable_prefix_caching"] != want:
            raise AssertionError(
                f"{log_path.name}: asked {flag}, engine resolved "
                f"enable_prefix_caching={ident['enable_prefix_caching']}"
            )
    ident["argv_prefix_caching_flag"] = next(
        (a for a in args if a.endswith("enable-prefix-caching")), None
    )
    ident["sampler_env"] = env.get("VLLM_USE_FLASHINFER_SAMPLER")
    log_path.with_name(log_path.name + ".identity.json").write_text(
        json.dumps(ident, indent=1)
    )
