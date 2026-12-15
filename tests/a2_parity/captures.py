# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filesystem-capture request helper shared by the engine-level cases."""

from __future__ import annotations

import json
import os
import time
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


def request(
    base: str,
    root: Path,
    tag: str,
    messages: list[dict],
    hooks: dict | None = None,
    positions="all_prompt",
    salt: str | None = None,
    max_tokens: int = 1,
    extra: dict | None = None,
) -> dict:
    """Send one captured chat request; return the response (usage, capture status)."""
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
    return out


def capture(
    base: str,
    root: Path,
    tag: str,
    messages: list[dict],
    hooks: dict | None = None,
    **kw,
) -> Rows:
    """Request and read immediately, as MLS does: no waiting for the writer."""
    out = request(base, root, tag, messages, hooks, **kw)
    rows = load(root, tag, hooks or HOOKS)
    rows.completion_tokens = int(out["usage"]["completion_tokens"])
    rows.usage = out["usage"]
    return rows


def diagnose(
    root: Path, tag: str, hooks: dict, seconds: float = 120.0, every: float = 5.0
) -> dict:
    """File state at once and then every ``every`` s: sidecar keys, size, completion."""
    paths = [
        Path(root) / "a2" / tag / f"{layer}_{hook}.bin"
        for hook, layers in hooks.items()
        for layer in layers
    ]

    def snap(p: Path) -> dict:
        sc = p.with_suffix(".json")
        meta = json.loads(sc.read_text()) if sc.exists() else {}
        return {
            "size": p.stat().st_size if p.exists() else None,
            "sidecar_keys": sorted(meta),
            "has_shape": "shape" in meta,
        }

    t0 = time.time()
    out = {p.name: [dict(t=0.0, **snap(p))] for p in paths}
    while time.time() - t0 < seconds and not all(
        v[-1]["has_shape"] and v[-1]["size"] for v in out.values()
    ):
        time.sleep(every)
        for p in paths:
            out[p.name].append(dict(t=round(time.time() - t0, 1), **snap(p)))
    return out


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
