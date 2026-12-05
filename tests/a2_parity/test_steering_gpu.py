# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Neuron-steering A2 cases (owner: piotrm-mls-steering). Needs a GPU and cached Qwen3.5-9B.

Reference and candidate run as separate servers on the same GPU: the reference is the
4760baf build (``--a2-reference-python``), the candidate is this checkout.
Base (unsteered) divergence is upstream drift, not steering: the test stops with the first
divergence index for the owner instead of judging steered rows.
"""

from __future__ import annotations

import json
import urllib.request

import pytest

from tests.a2_parity import client
from tests.a2_parity.server import serve

pytestmark = pytest.mark.a2_gpu

SPECS = {
    "reflect": "reflect:top2:0.5:16:all",
    "amplify": "amplify:top2:0.5:16:all",
}
GRAPH_MODES = {
    "piecewise": {"cudagraph_mode": "PIECEWISE"},
    "full": {"cudagraph_mode": "FULL"},
}


def _args(
    snapshot: str, ranking: str, mode: str, extra: list[str] | None = None
) -> list[str]:
    return [
        "--model",
        snapshot,
        "--served-model-name",
        client.SERVED,
        "--dtype",
        "bfloat16",
        "--max-num-seqs",
        "64",
        "--enable-prefix-caching",
        "--neuron-steering-ranking",
        ranking,
        "--compilation-config",
        json.dumps(GRAPH_MODES[mode]),
        *(extra or []),
    ]


def _outputs(base: str) -> dict[str, list[list[int]]]:
    out = {"base": [client.chat_tokens(base, p) for p in client.PROMPTS]}
    for name, spec in SPECS.items():
        out[name] = [client.chat_tokens(base, p, spec=spec) for p in client.PROMPTS]
    return out


@pytest.fixture(scope="module", params=sorted(GRAPH_MODES))
def graph_mode(request):
    return request.param


@pytest.fixture(scope="module")
def candidate_outputs(
    request,
    graph_mode,
    server_env,
    candidate_python,
    qwen_snapshot,
    ranking_path,
    art_dir,
):
    with serve(
        candidate_python,
        _args(qwen_snapshot, ranking_path, graph_mode),
        art_dir / f"candidate_{graph_mode}.log",
        server_env,
    ) as base:
        return _outputs(base)


@pytest.fixture(scope="module")
def reference_outputs(
    request,
    graph_mode,
    server_env,
    reference_python,
    qwen_snapshot,
    ranking_path,
    art_dir,
):
    with serve(
        reference_python,
        _args(qwen_snapshot, ranking_path, graph_mode),
        art_dir / f"reference_{graph_mode}.log",
        server_env,
    ) as base:
        return _outputs(base)


def test_base_parity(graph_mode, candidate_outputs, reference_outputs, recorder):
    div = [
        client.first_divergence(a, b)
        for a, b in zip(candidate_outputs["base"], reference_outputs["base"])
    ]
    recorder.add("S2", **{graph_mode: {"first_divergence": div}})
    assert all(d is None for d in div), (
        f"base differs from reference at {div}: upstream drift, owner classification required"
    )


def test_steered_parity(graph_mode, candidate_outputs, reference_outputs, recorder):
    if any(
        client.first_divergence(a, b) is not None
        for a, b in zip(candidate_outputs["base"], reference_outputs["base"])
    ):
        pytest.fail(
            "base diverges; stop and send the first divergence to piotrm-mls-steering"
        )
    res = {}
    for name in SPECS:
        div = [
            client.first_divergence(a, b)
            for a, b in zip(candidate_outputs[name], reference_outputs[name])
        ]
        differs = [
            a != b for a, b in zip(candidate_outputs[name], candidate_outputs["base"])
        ]
        res[name] = {"first_divergence": div, "differs_from_base": differs}
        assert all(d is None for d in div), f"{name} diverges from reference at {div}"
        assert all(differs), f"{name} output equals base for some prompt: {differs}"
    recorder.add("S3", **{graph_mode: res})


@pytest.fixture(scope="module")
def candidate_server(
    server_env, candidate_python, qwen_snapshot, ranking_path, art_dir
):
    with serve(
        candidate_python,
        _args(qwen_snapshot, ranking_path, "piecewise"),
        art_dir / "candidate_batching.log",
        server_env,
    ) as base:
        yield base


def test_mixed_batch(candidate_server, recorder):
    solo = [client.chat_tokens(candidate_server, p) for p in client.PROMPTS[:6]]
    jobs = [{"prompt": client.PROMPTS[0], "spec": SPECS["reflect"]}]
    jobs += [{"prompt": p} for p in client.PROMPTS[:6]] + [
        {"prompt": client.PROMPTS[0]}
    ] * 3
    outs = client.chat_many(candidate_server, jobs)
    unsteered = outs[1:]
    expected = solo + [solo[0]] * 3
    div = [client.first_divergence(a, b) for a, b in zip(unsteered, expected)]
    recorder.add("S4", first_divergence=div, batch_size=len(jobs))
    assert len(jobs) - 1 >= 8 and all(d is None for d in div), div


def test_preempt_resume(
    server_env, candidate_python, qwen_snapshot, ranking_path, art_dir, recorder
):
    """Tiny KV pool forces preemption; resumed requests must match uncontended runs."""
    args = _args(
        qwen_snapshot,
        ranking_path,
        "piecewise",
        ["--num-gpu-blocks-override", "160", "--max-num-seqs", "16"],
    )
    with serve(
        candidate_python, args, art_dir / "candidate_preempt.log", server_env
    ) as base:
        spec = SPECS["amplify"]
        solo = {
            p: client.chat_tokens(base, p, spec=spec, max_tokens=256)
            for p in client.PROMPTS
        }
        jobs = [
            {"prompt": p, "spec": spec, "max_tokens": 256} for p in client.PROMPTS
        ] * 4
        outs = client.chat_many(base, jobs, workers=len(jobs))
        div = [
            client.first_divergence(o, solo[j["prompt"]]) for o, j in zip(outs, jobs)
        ]
        with urllib.request.urlopen(base + "/metrics") as r:
            text = r.read().decode()
        pre = sum(
            float(line.rsplit(" ", 1)[1])
            for line in text.splitlines()
            if line.startswith("vllm:num_preemptions_total")
        )
        recorder.add("S5", first_divergence=div, preemptions=pre)
        assert pre > 0, (
            "no preemption occurred: increase load or lower --num-gpu-blocks-override"
        )
        assert all(d is None for d in div), div
