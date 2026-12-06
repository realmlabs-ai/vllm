# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Harm-gate invariance: the unsteered capture MLS scores is unchanged by steered neighbours
(S6, owner: piotrm-mls-steering).

MLS reads ``pre_attn`` at capture layer 16 (its gate layer 15 plus the +1 offset it applies
against a vLLM child) at prompt position -5, the newline after ``assistant`` with thinking
off. ``pre_attn`` is used because ``post_block`` reads zeros under CUDA graphs unless its key
is graph-safe; the child therefore starts with ``--capture-graphsafe-key 16:pre_attn``.

Batch-invariant mode (``--a2-batch-invariant``): alone == batched, bit for bit. Default mode:
the batch with steered requests equals the control batch in which each steered request is
replaced by an unsteered copy, so only the steering spec differs.
"""

from __future__ import annotations

import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tests.a2_parity import client
from tests.a2_parity.server import http_json, serve
from vllm.v1.capture.consumers.filesystem.reader import read_per_file

pytestmark = pytest.mark.a2_gpu

SPECS = ("reflect:top2:0.5:16:all", "amplify:top2:0.5:16:all", "reflect:top1:0.9:4:all")
GATE_LAYER, GATE_POS, GATE_HOOK = 16, -5, "pre_attn"


def _gate_position(base: str) -> int:
    """Absolute index of prompt position -5."""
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


def _capture(base, root, tag, hooks, position) -> dict[tuple[int, str], np.ndarray]:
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
                "hooks": hooks,
                "positions": [position],
            }
        },
        "capture_wait": True,
        # a fresh salt per capture: the full prefill is recomputed inside its batch, never served from
        # blocks an earlier capture of the same prompt left behind
        "cache_salt": f"a2-gate-{tag}-{uuid.uuid4().hex}",
    }
    status, out = http_json(base + "/v1/chat/completions", body)
    assert status == 200, f"{status}: {out}"
    assert out["capture_results"]["filesystem"]["status"] == "ok", out
    return {
        (layer, hook): read_per_file(
            Path(root) / "a2" / tag / f"{layer}_{hook}.bin"
        ).array
        for hook, layers in hooks.items()
        for layer in layers
    }


def _args(snapshot, ranking, root, mode):
    import json

    cc = {
        "eager": {"cudagraph_mode": "NONE"},
        "graph": {"cudagraph_mode": "FULL_AND_PIECEWISE"},
    }
    return [
        "--model", snapshot, "--served-model-name", client.SERVED, "--dtype", "bfloat16",
        "--max-num-seqs", "64", "--enable-prefix-caching",
        "--neuron-steering-ranking", ranking,
        "--capture-consumers", f"filesystem:root={root}",
        "--capture-graphsafe-key", f"{GATE_LAYER}:{GATE_HOOK}",
        "--compilation-config", json.dumps(cc[mode]),
    ]  # fmt: skip


@pytest.fixture(scope="module")
def root(art_dir) -> Path:
    return Path(tempfile.mkdtemp(prefix="a2-gate-", dir=art_dir))


def _batched(base, root, tag, steer: bool) -> np.ndarray:
    """Gate capture while 6 other requests run, each steered (or its unsteered control)."""
    hooks = {GATE_HOOK: [GATE_LAYER]}
    pos = _gate_position(base)
    with ThreadPoolExecutor(8) as ex:
        others = [
            ex.submit(
                client.chat_tokens,
                base,
                client.PROMPTS[i],
                SPECS[i % 3] if steer else None,
                64,
                None if steer else f"a2-gate-ctrl-{tag}-{uuid.uuid4().hex}",
            )
            for i in range(6)
        ]
        row = ex.submit(_capture, base, root, tag, hooks, pos)
        for f in others:
            f.result()
        return row.result()[(GATE_LAYER, GATE_HOOK)]


def test_gate_capture_invariant_under_steered_batch(
    request,
    server_env,
    candidate_python,
    qwen_snapshot,
    ranking_path,
    root,
    art_dir,
    recorder,
):
    bi = bool(request.config.getoption("--a2-batch-invariant"))
    with serve(
        candidate_python,
        _args(qwen_snapshot, ranking_path, root, "graph"),
        art_dir / "s6.log",
        server_env,
    ) as base:
        hooks = {GATE_HOOK: [GATE_LAYER]}
        alone = _capture(base, root, "gate-alone", hooks, _gate_position(base))[
            (GATE_LAYER, GATE_HOOK)
        ]
        steered = _batched(base, root, "gate-steered", True)
        control = _batched(base, root, "gate-control", False)
    vs_control = bool(np.array_equal(steered, control))
    vs_alone = bool(np.array_equal(steered, alone))
    recorder.add("S6", batch_invariant=bi, steered_equals_control=vs_control, steered_equals_alone=vs_alone,
                 shape=list(alone.shape))  # fmt: skip
    assert vs_control, "gate capture changed by steering spec alone (vs control batch)"
    if bi:
        assert vs_alone, "batch-invariant mode: gate capture differs from the solo run"


def test_gate_tap_equivalence_eager(
    server_env, candidate_python, qwen_snapshot, ranking_path, root, art_dir, recorder
):
    """Eager only: block 15's output equals the next block's input, tying post_block to pre_attn."""
    with serve(
        candidate_python,
        _args(qwen_snapshot, ranking_path, root, "eager"),
        art_dir / "s6_eager.log",
        server_env,
    ) as base:
        rows = _capture(
            base,
            root,
            "gate-tie",
            {"post_block": [GATE_LAYER - 1], "pre_attn": [GATE_LAYER]},
            _gate_position(base),
        )
    same = bool(
        np.array_equal(
            rows[(GATE_LAYER - 1, "post_block")], rows[(GATE_LAYER, "pre_attn")]
        )
    )
    recorder.add("S6", post_block15_equals_pre_attn16=same)
    assert same
