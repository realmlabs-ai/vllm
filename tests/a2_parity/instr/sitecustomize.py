# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Test-only tracing for the start-up capture conflict (put this directory on PYTHONPATH).

Logs one JSON line per event to ``$A2_INSTR_LOG``: CUDA graph ``capture_begin``/``capture_end``
(so the log knows when any capture is in flight), every ``submit_chunk`` of the streaming
consumers with the caller's stack and thread, the first egress item, and the capture manager's
``build_step_plan`` / ``dispatch_step_captures``. It changes no behaviour and no source file.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import subprocess
import sys
import threading
import time
import traceback

LOG = os.environ.get("A2_INSTR_LOG")
STATE = {"capturing": 0}


def _gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.split()
        return max(int(float(x)) for x in out)
    except Exception:
        return None


MEM_EVENTS = {"capture_begin", "sae_submit_chunk", "sae_submit_chunk_batch"}


def _emit(event: str, **kw) -> None:
    if not LOG:
        return
    if event in MEM_EVENTS:
        kw["gpu_used_mib"] = _gpu_used_mib()
    rec = {
        "t": round(time.time(), 3),
        "pid": os.getpid(),
        "thread": threading.current_thread().name,
        "event": event,
        "capturing": STATE["capturing"],
        **kw,
    }
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _stack(n: int = 9) -> list[str]:
    return [
        f"{f.filename.rsplit('/', 3)[-1]}:{f.lineno} {f.name}"
        for f in traceback.extract_stack()[-n - 2 : -2]
    ]


def _wrap(cls, name: str, event: str, with_stack: bool = True, detail=None) -> None:
    orig = getattr(cls, name, None)
    if orig is None:
        return

    def wrapper(self, *a, **k):
        extra = {"detail": detail(self, *a, **k)} if detail else {}
        _emit(event, stack=_stack() if with_stack else None, **extra)
        return orig(self, *a, **k)

    wrapper.__wrapped__ = orig
    setattr(cls, name, wrapper)


def _patch_graphs(mod) -> None:
    cls = mod.CUDAGraph
    cb, ce = cls.capture_begin, cls.capture_end

    def begin(self, *a, **k):
        STATE["capturing"] += 1
        _emit("capture_begin", stack=_stack(6))
        return cb(self, *a, **k)

    def end(self, *a, **k):
        try:
            return ce(self, *a, **k)
        finally:
            _emit("capture_end")
            STATE["capturing"] = max(0, STATE["capturing"] - 1)

    cls.capture_begin, cls.capture_end = begin, end


def _chunk_detail(self, chunk, *a, **k):
    t = getattr(chunk, "tensor", None)
    return {
        "key": str(getattr(chunk, "key", None)),
        "rows": getattr(t, "shape", None) and list(t.shape),
    }


def _patch_consumer(mod) -> None:
    for cname in ("SaeStreamingConsumer",):
        cls = getattr(mod, cname, None)
        if cls is None:
            continue
        _wrap(cls, "submit_chunk", "sae_submit_chunk", detail=_chunk_detail)
        _wrap(
            cls,
            "submit_chunk_batch",
            "sae_submit_chunk_batch",
            detail=lambda self, chunks, *a, **k: {"n": len(chunks)},
        )
        _wrap(cls, "_start_locked", "sae_start_locked")


def _patch_manager(mod) -> None:
    cls = getattr(mod, "CaptureManager", None)
    if cls is None:
        return
    _wrap(cls, "build_step_plan", "manager_build_step_plan", with_stack=False)
    _wrap(cls, "dispatch_step_captures", "manager_dispatch_step_captures")
    _wrap(cls, "consume_step_plan", "manager_consume_step_plan", with_stack=False)


HOOKS = {
    "torch.cuda.graphs": _patch_graphs,
    "realm_vllm_streaming.consumer": _patch_consumer,
    "vllm.v1.capture.manager": _patch_manager,
}


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in HOOKS:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = (
                finder.find_spec(name, path, target)
                if hasattr(finder, "find_spec")
                else None
            )
            if spec is not None and spec.loader is not None:
                loader = spec.loader
                orig_exec = loader.exec_module

                def exec_module(module, _o=orig_exec, _n=name):
                    _o(module)
                    try:
                        HOOKS[_n](module)
                        _emit("patched", module=_n)
                    except Exception as e:  # tracing must never break the engine
                        _emit("patch_failed", module=_n, error=repr(e))

                loader.exec_module = exec_module
                return spec
        return None


if LOG:
    sys.meta_path.insert(0, _Finder())
    _emit("sitecustomize_loaded", argv=sys.argv[:4])
