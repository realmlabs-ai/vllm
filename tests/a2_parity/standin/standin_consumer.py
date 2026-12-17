# ruff: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stand-in for a streaming consumer that does CUDA work on its own thread.

``sae_streaming`` encodes each chunk on a thread it starts lazily on the first capture it
receives. A CUDA call from such a thread while the engine captures a graph invalidates the
capture. This consumer reproduces that without MLS or the SAE weights: the first finalized
capture starts a thread that keeps issuing ``topk`` on a side stream. It also appends every
request id it receives to ``log`` so a test can require that no engine-internal request
(warm-up, profiling) ever reaches a consumer.
"""

from __future__ import annotations

import threading
from typing import Any

import torch

from vllm.v1.capture.consumer import CaptureConsumer
from vllm.v1.capture.types import CaptureSpec


class CudaThreadConsumer(CaptureConsumer):
    location = "worker"

    def __init__(self, vllm_config: Any, params: dict[str, Any]) -> None:
        self._layer = int(params.get("layer", 17))
        self._hook = params.get("hook", "pre_attn")
        self._log = params["log"]
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def global_capture_spec(self) -> CaptureSpec:
        return CaptureSpec(hooks={self._hook: [self._layer]}, positions="all")

    @classmethod
    def declared_graphsafe_keys(cls, params: dict[str, Any]) -> list[str]:
        return [f"{int(params.get('layer', 17))}:{params.get('hook', 'pre_attn')}"]

    def _busy(self) -> None:
        stream = torch.cuda.Stream()
        x = torch.randn(512, 4096, device="cuda")
        while not self._stop.is_set():
            with torch.cuda.stream(stream):
                torch.topk(x, 50, dim=-1)
                x.nonzero()
            stream.synchronize()

    def on_capture(
        self, key: Any, tensor: torch.Tensor, sidecar: dict[str, Any]
    ) -> None:
        with open(self._log, "a") as f:
            f.write(f"{key[0]}\n")
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._busy, daemon=True)
                self._thread.start()

    def shutdown(self, timeout: float = 30.0) -> None:
        self._stop.set()
