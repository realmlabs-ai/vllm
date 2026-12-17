# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The deployed Qwen child must start with its streaming capture consumers and graphs on.

The production child (MLS ``qwen_3_5`` on the GH200s) runs the ``filesystem``, ``sae_streaming``
(layer 17, global) and ``lens_streaming`` (layers 1-31) consumers with 34 graph-safe keys and CUDA
graphs. A consumer whose thread issues CUDA calls while the engine captures a graph invalidates
the capture and the engine never starts. This boots each build with exactly that configuration
and requires start-up, one request and no consumer error in the log.

Inputs (environment): ``A2_STREAMING_MLS`` (MLS checkout containing ``integrations/vllm_streaming``
and ``src``), ``A2_STREAMING_SITE`` (a directory holding the ``realm_vllm_streaming`` dist-info
with its ``vllm.capture_consumers`` entry points), ``A2_SAE_REPO`` (HF repo id of the SAE; the
server reads it from the HF cache), ``A2_INSTR_LOG`` (optional tracing, see ``instr/``).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from tests.a2_parity import client
from tests.a2_parity.budget import gpu_idle
from tests.a2_parity.server import http_json, serve

HERE = Path(__file__).resolve().parent
SAE_SIGNAL = "qwen3_5_9b_base_l16_64k_topk50"
GRAPHSAFE_ALL = [f"{i}:pre_attn" for i in range(1, 32)] + [
    "31:post_norm",
    "31:post_attn",
    "31:mlp_out",
]


ARMS = ["cand", "fixed", "fork"]


def _arm_python_and_path(arm, request):
    """``fixed`` = the candidate venv with ``A2_FIXED_TREE`` (a copy of the candidate's ``vllm``
    package with the fix applied) ahead of it on ``PYTHONPATH``."""
    opt = "--a2-reference-python" if arm == "fork" else "--a2-candidate-python"
    python = request.config.getoption(opt)
    if not python:
        pytest.skip(f"{opt} not given")
    if arm != "fixed":
        return python, []
    tree = os.environ.get("A2_FIXED_TREE")
    if not tree:
        pytest.skip("A2_FIXED_TREE not set")
    return python, [tree]


def _consumers(mls: str, sae_repo: str, tag: str) -> list[str]:
    sae = (
        f"sae_streaming:stream_addr=ipc:///tmp/a2-sae-{tag}.sock,layer=17,hook=pre_attn,"
        f"emit=sae,sae_src={mls}/integrations/vllm_streaming/sae_adapter.py,sae_dir={sae_repo},"
        f"signal_name={SAE_SIGNAL},ctl_addr=ipc:///tmp/a2-sae-{tag}.sock-ctl,stats_interval_s=2,"
        "queue_size=4096"
    )
    lens = f"lens_streaming:stream_addr=ipc:///tmp/a2-lens-{tag}.sock,layers=1-31,hook=pre_attn"
    return ["--capture-consumers", sae, "--capture-consumers", lens]


def _start_args(snapshot, root, ranking, mls, sae_repo, tag, util):
    keys = dict.fromkeys(["17:pre_attn", "20:pre_attn", "21:pre_attn", *GRAPHSAFE_ALL])
    return [
        "--model", snapshot, "--served-model-name", client.SERVED, "--dtype", "bfloat16",
        "--gpu-memory-utilization", util, "--max-model-len", "262144", "--max-num-seqs", "64",
        "--enable-prefix-caching", "--no-enable-log-requests",
        "--capture-consumers", f"filesystem:root={root}", *_consumers(mls, sae_repo, tag),
        "--neuron-steering-ranking", ranking, "--capture-activation-cache-gb", "2.0",
        *[x for k in keys for x in ("--capture-graphsafe-key", k)],
    ]  # fmt: skip


@pytest.fixture(scope="module")
def root(art_dir) -> Path:
    return Path(tempfile.mkdtemp(prefix="a2-cap-", dir=art_dir))


@pytest.mark.parametrize("arm", ARMS)
def test_child_starts_with_streaming_consumers_and_graphs(
    arm, request, qwen_snapshot, ranking_path, root, art_dir, recorder
):
    mls = os.environ.get("A2_STREAMING_MLS")
    site = os.environ.get("A2_STREAMING_SITE")
    sae_repo = os.environ.get("A2_SAE_REPO", "realmlabs-ai/Qwen3.5-9B-Base-SAE")
    if not (mls and site):
        pytest.skip("A2_STREAMING_MLS / A2_STREAMING_SITE not set")
    python, front = _arm_python_and_path(arm, request)
    log = art_dir / f"streaming_start_{arm}.log"
    env = {
        "PYTHONPATH": os.pathsep.join(
            [
                *front,
                str(HERE / "instr"),
                f"{mls}/integrations/vllm_streaming",
                f"{mls}/src",
                site,
            ]
        ),
        "A2_INSTR_LOG": str(art_dir / f"streaming_start_{arm}.instr.jsonl"),
    }
    util = os.environ.get("A2_STREAMING_UTIL", "0.39")
    args = _start_args(qwen_snapshot, root, ranking_path, mls, sae_repo, arm, util)
    out = {"arm": arm, "gpu_used_before": gpu_idle()[1].get("mem_used_mib")}
    try:
        with serve(python, args, log, env) as base:
            status, resp = http_json(
                base + "/v1/chat/completions",
                {
                    "model": client.SERVED,
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
                timeout=600,
            )
            out.update(started=True, status=status)
            assert status == 200, resp
    except RuntimeError as e:
        out.update(started=False, error=str(e)[:300])
        raise
    finally:
        text = log.read_text(errors="replace") if log.exists() else ""
        out["egress_failures"] = text.count("egress processing failed")
        recorder.add("STREAM_START", **{arm: out})
    assert out["egress_failures"] == 0, out


@pytest.mark.parametrize("arm", ARMS)
def test_child_starts_with_cuda_thread_consumer_and_graphs(
    arm, request, qwen_snapshot, ranking_path, root, art_dir, recorder
):
    """The same start-up with a stand-in consumer (no MLS, no SAE weights; runs anywhere).

    The consumer starts a CUDA thread on its first capture, so any engine-internal request that
    reaches it before graph capture breaks start-up; its log must list no synthetic request.
    """
    python, front = _arm_python_and_path(arm, request)
    log = art_dir / f"standin_start_{arm}.log"
    seen = art_dir / f"standin_start_{arm}.requests"
    seen.unlink(missing_ok=True)
    env = {
        "PYTHONPATH": os.pathsep.join([*front, str(HERE / "standin")]),
        "A2_INSTR_LOG": str(art_dir / f"standin_start_{arm}.instr.jsonl"),
    }
    keys = dict.fromkeys(["17:pre_attn", *GRAPHSAFE_ALL])
    args = [
        "--model", qwen_snapshot, "--served-model-name", client.SERVED, "--dtype", "bfloat16",
        "--gpu-memory-utilization", os.environ.get("A2_STREAMING_UTIL", "0.39"),
        "--max-model-len", "262144", "--max-num-seqs", "64", "--enable-prefix-caching",
        "--no-enable-log-requests", "--capture-consumers", f"filesystem:root={root}",
        "--capture-consumers", f"standin_cuda:layer=17,hook=pre_attn,log={seen}",
        "--neuron-steering-ranking", ranking_path, "--capture-activation-cache-gb", "2.0",
        *[x for k in keys for x in ("--capture-graphsafe-key", k)],
    ]  # fmt: skip
    out = {"arm": f"standin_{arm}"}
    try:
        with serve(python, args, log, env) as base:
            status, resp = http_json(
                base + "/v1/chat/completions",
                {"model": client.SERVED, "messages": [{"role": "user", "content": "Say hello."}],
                 "max_tokens": 8, "temperature": 0.0},
                timeout=600,
            )  # fmt: skip
            out.update(started=True, status=status)
            assert status == 200, resp
    except RuntimeError as e:
        out.update(started=False, error=str(e)[:300])
        raise
    finally:
        ids = seen.read_text().split() if seen.exists() else []
        out["internal_requests"] = [i for i in ids if i.startswith("_")]
        recorder.add("STREAM_START", **{f"standin_{arm}": out})
    assert not out["internal_requests"], out
