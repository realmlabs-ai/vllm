# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filesystem-capture request helper shared by the engine-level cases."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tests.a2_parity import client, env
from tests.a2_parity.distance import to_float32
from tests.a2_parity.server import http_json
from vllm.v1.capture.consumers.filesystem.reader import read_per_file

TAPS = ("pre_attn", "post_attn", "mlp_out", "post_block")
# Qwen3.5-9B has 32 layers; layer_types is LLLF x8 (L = GDN linear, F = full attention).
# A2_C1_LAYERS="0,1,2,3,..." widens the tapped set (default: the original seven).
LAYERS = tuple(
    int(x) for x in os.environ.get("A2_C1_LAYERS", "0,1,16,17,20,21,31").split(",")
)
HOOKS = {**{t: list(LAYERS) for t in TAPS}, "post_norm": [31]}


@dataclass
class Rows:
    arrays: dict[tuple[int, str], np.ndarray]  # float32, (rows, hidden)
    sha256: dict[tuple[int, str], str]
    dtype: dict[tuple[int, str], str]
    completion_tokens: int = 0
    usage: dict = field(default_factory=dict)


def capture(
    base: str,
    root: Path,
    tag: str,
    messages: list[dict],
    hooks: dict | None = None,
    positions="all_prompt",
    salt: str | None = None,
    max_tokens: int = 1,
    extra: dict | None = None,
) -> Rows:
    hooks = hooks or HOOKS
    body = {
        "model": client.SERVED,
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
        "capture": {
            "filesystem": {
                "request_id": tag,
                "tag": "a2",
                "hooks": hooks,
                "positions": positions,
            }
        },
        "capture_wait": True,
    }
    if salt:
        body["cache_salt"] = salt
    body.update(extra or {})
    status, out = http_json(base + "/v1/chat/completions", body)
    assert status == 200, f"{status}: {out}"
    res = out["capture_results"]["filesystem"]
    assert res["status"] == "ok", res
    rows = load(root, tag, hooks)
    rows.completion_tokens = int(out["usage"]["completion_tokens"])
    rows.usage = out["usage"]
    return rows


def load(root: Path, tag: str, hooks: dict) -> Rows:
    arrays, sha, dt = {}, {}, {}
    for hook, layers in hooks.items():
        for layer in layers:
            path = Path(root) / "a2" / tag / f"{layer}_{hook}.bin"
            e = read_per_file(path)
            arrays[(layer, hook)] = to_float32(e.array, e.dtype)
            sha[(layer, hook)] = env.sha256_file(path)
            dt[(layer, hook)] = e.dtype
    return Rows(arrays, sha, dt)


def zero_rows(a: np.ndarray) -> int:
    return int((np.abs(a).sum(axis=-1) == 0).sum())
