# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Real-consumer smoke (CS1): ml-train's fork capture consumer against the rebase child.

``realmlabs-ai/ml-train`` ``src/mltrain/extract/vllm_capture.py`` (the ``mltrain vllm-extract`` connector)
is the one consumer of the fork's capture API that lives outside MLS. This test runs ITS code, unmodified,
from a pinned source tree (``A2_MLTRAIN_SRC``: the ``src`` directory of a checkout; ``A2_MLTRAIN_SHA``: the
commit, recorded), against a production-style child:

- protocol: ``VLLMCapture`` sends the consumer's exact wire request (``POST /v1/completions``, ``prompt`` =
  token ids, ``capture_wait``, multi-layer ``pre_attn`` hooks, ``positions: all_prompt``) and parses
  ``capture_results.filesystem.payload`` plus the ``.bin``/``.json`` sidecars. Asserted: the child ran the
  same token ids, every layer is present, shape is ``(tokens, layers, width)`` in the requested order.
- numerics: the consumer's own ``read_site_check`` (HF ``hidden_states[L+1]`` against ``pre_attn@(L+1)``,
  and the neighbours) at its documented check layers and its default tolerance. The verdict is RECORDED,
  not asserted: a numerical exceedance is reported separately from protocol compatibility and the
  tolerance is never changed here.

Reads only; nothing in ml-train is modified.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

from tests.a2_parity import fixtures, logparse
from tests.a2_parity.conftest import CANDIDATE_COMMIT, REFERENCE_COMMIT
from tests.a2_parity.server import serve
from tests.a2_parity.test_capture_gpu import _args, token_ids

pytestmark = pytest.mark.a2_gpu

EXTRACT_LAYERS = [6, 7, 10, 11, 14, 15, 18, 19, 22, 23]  # ml-train's documented example
CHECK_LAYERS = [6, 7, 22, 23]  # its documented read-site check layers
TOL_REL_FRO = 0.05  # the consumer's default, unchanged


@pytest.fixture(scope="module")
def mltrain():
    src = os.environ.get("A2_MLTRAIN_SRC")
    if not src or not (Path(src) / "mltrain").is_dir():
        pytest.skip("A2_MLTRAIN_SRC (the ml-train src directory) not set")
    sys.path.insert(0, src)
    from mltrain.extract import backbones, vllm_capture

    return vllm_capture, backbones


@pytest.fixture(scope="module")
def smoke(
    mltrain,
    server_env,
    candidate_python,
    reference_python,
    qwen_snapshot,
    probes_dir,
    art_dir,
):
    vc, bb_mod = mltrain
    root = Path(tempfile.mkdtemp(prefix="a2-cap-cs1-", dir=art_dir))
    keys = [
        x
        for L in EXTRACT_LAYERS
        for x in ("--capture-graphsafe-key", f"{L + 1}:pre_attn")
    ]
    num_layers, width = vc.model_shape(qwen_snapshot)
    # the HF side runs on the CPU as in the consumer's default (--hf-device cpu), while a child holds the GPU
    bb = bb_mod.load("qwen3_5", qwen_snapshot, device="cpu")
    out = {}
    for arm, py, commit in (
        ("cand", candidate_python, CANDIDATE_COMMIT),
        ("fork", reference_python, REFERENCE_COMMIT),
    ):
        log = art_dir / f"cs1_{arm}.log"
        args = _args(qwen_snapshot, root, "graph", extra=keys)
        with serve(py, args, log, server_env) as base:
            logparse.assert_build(log, commit)
            rows = [
                token_ids(base, fixtures.f1(probes_dir, "short")),
                token_ids(
                    base,
                    [
                        {
                            "role": "user",
                            "content": "Give me a short plan for learning the guitar in a month.",
                        }
                    ],
                ),
            ]
            cap = vc.VLLMCapture(
                base,
                qwen_snapshot,
                root,
                num_layers=num_layers,
                width=width,
                run_tag=f"a2-cs1-{arm}",
            )
            ident = cap.identity(EXTRACT_LAYERS)
            cap.check_capacity(max(len(r) for r in rows))
            outs = [cap(r, EXTRACT_LAYERS) for r in rows]
            read_site = vc.read_site_check(
                cap, bb, rows, CHECK_LAYERS, tol_rel_fro=TOL_REL_FRO
            )
        out[arm] = {
            "rows": rows,
            "outs": outs,
            "ident": ident,
            "read_site": read_site,
            "width": width,
        }
    return out


def test_cs1_consumer_protocol(smoke, recorder):
    for arm, res in smoke.items():
        rows, outs, ident = res["rows"], res["outs"], res["ident"]
        for ids, out in zip(rows, outs):
            assert out["token_ids"] == ids, f"{arm}: the child ran different token ids"
            assert tuple(out["hidden_states"].shape) == (
                len(ids),
                len(EXTRACT_LAYERS),
                res["width"],
            )
            assert float(out["hidden_states"].float().abs().sum()) > 0
        assert ident["layer_hooks"] == {
            f"L{L}": f"pre_attn@{L + 1}" for L in EXTRACT_LAYERS
        }
        recorder.add(
            "CS1",
            **{
                arm: {
                    "protocol": "passed: /v1/completions token-id prompt, capture_wait, multi-layer pre_attn, payload and sidecar parsing, token and row order",
                    "rows": [len(r) for r in rows],
                    "vllm_version": ident.get("vllm_version"),
                    "served_model": ident.get("served_model"),
                }
            },
        )
    recorder.add(
        "CS1",
        mltrain_sha=os.environ.get("A2_MLTRAIN_SHA", "unset"),
        layers=EXTRACT_LAYERS,
    )


def test_cs1_read_site_check_recorded(smoke, recorder):
    """Records the consumer's own per-layer numbers and verdict for both builds at its default tolerance.

    A FAIL is a number to report, not a protocol failure; the tolerance is never changed here.
    """
    recorder.add(
        "CS1",
        read_site_tol_rel_fro=TOL_REL_FRO,
        read_site_check_layers=CHECK_LAYERS,
        read_site={
            arm: {
                "passed": res["read_site"]["passed"],
                "conclusion": res["read_site"]["conclusion"],
                "layers": res["read_site"]["layers"],
            }
            for arm, res in smoke.items()
        },
    )
