# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Harm-gate invariance: an unsteered capture at layer 15 / gate position is bit-identical
alone and batched with differently steered requests (owner: piotrm-mls-steering).

MLS reads the residual at prompt position -5 (the newline after ``assistant``, thinking off)
at capture layer 15 and scores it; the fork must return the unsteered residual even when
steered requests share the batch.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from tests.a2_parity import client
from tests.a2_parity.server import http_json, serve
from vllm.v1.capture.consumers.filesystem.reader import read_per_file

pytestmark = pytest.mark.a2_gpu

SPECS = ("reflect:top2:0.5:16:all", "amplify:top2:0.5:16:all", "reflect:top1:0.9:4:all")
# Layer 15 is gate_v2's layer 16 minus one. The hook is the residual after block 15;
# confirm with piotrm-mls-steering that MLS reads the same hook.
GATE_LAYER, GATE_POS, GATE_HOOK = 15, -5, "post_block"


def _gate_position(base: str) -> int:
    """Absolute index of prompt position -5 (the newline after ``assistant``)."""
    status, out = http_json(
        base + "/tokenize",
        {
            "model": client.SERVED,
            "messages": [{"role": "user", "content": client.GATE_PROMPT}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert status == 200, f"{status}: {out}"
    return int(out["count"]) + GATE_POS


def _capture_gate_row(base: str, root: Path, tag: str) -> np.ndarray:
    """Unsteered gate capture request; returns the captured row (raw dtype)."""
    body = {
        "model": client.SERVED,
        "max_tokens": 1,
        "temperature": 0,
        "messages": [{"role": "user", "content": client.GATE_PROMPT}],
        "chat_template_kwargs": {"enable_thinking": False},
        "capture": {
            "filesystem": {
                "request_id": tag,
                "tag": "a2",
                "hooks": {GATE_HOOK: [GATE_LAYER]},
                "positions": [_gate_position(base)],
            }
        },
        "capture_wait": True,
    }
    status, out = http_json(base + "/v1/chat/completions", body)
    assert status == 200, f"{status}: {out}"
    res = out["capture_results"]["filesystem"]
    assert res["status"] == "ok", res
    return read_per_file(
        Path(root) / "a2" / tag / f"{GATE_LAYER}_{GATE_HOOK}.bin"
    ).array


@pytest.fixture(scope="module")
def server_with_capture(
    server_env, candidate_python, qwen_snapshot, ranking_path, art_dir
):
    root = Path(tempfile.mkdtemp(prefix="a2-capture-", dir=art_dir))
    args = [
        "--model",
        qwen_snapshot,
        "--served-model-name",
        client.SERVED,
        "--dtype",
        "bfloat16",
        "--max-num-seqs",
        "64",
        "--enable-prefix-caching",
        "--neuron-steering-ranking",
        ranking_path,
        "--capture-consumers",
        f"filesystem:root={root}",
    ]
    with serve(
        candidate_python, args, art_dir / "candidate_gate.log", server_env
    ) as base:
        yield base, root


def test_gate_capture_invariant_under_steered_batch(server_with_capture, recorder):
    base, root = server_with_capture
    alone = _capture_gate_row(base, root, "gate-alone")
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex:
        steered = [
            ex.submit(client.chat_tokens, base, client.PROMPTS[i], SPECS[i % 3], 64)
            for i in range(6)
        ]
        batched = ex.submit(_capture_gate_row, base, root, "gate-batched")
        for f in steered:
            f.result()
        got = batched.result()
    identical = bool(np.array_equal(alone, got))
    recorder.add(
        "S6", identical=identical, shape=list(alone.shape), dtype=str(alone.dtype)
    )
    assert identical, "gate capture changed when batched with steered requests"
