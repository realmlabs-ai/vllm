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


def _unsteered_equal(request, base, jobs, steered_idx, solo, control_jobs):
    """Unsteered outputs of a batch with steered requests, against the owner's two gates.

    Batch-invariant mode: token-identical to solo runs. Default mode: identical to the
    same batch with each steered request replaced by an unsteered copy of its prompt
    (the control), so only the steering spec differs between the two runs.
    """
    outs = client.chat_many(base, jobs, workers=len(jobs))
    ctrl = client.chat_many(base, control_jobs, workers=len(control_jobs))
    keep = [i for i in range(len(jobs)) if i not in steered_idx]
    vs_ctrl = [client.first_divergence(outs[i], ctrl[i]) for i in keep]
    vs_solo = [client.first_divergence(outs[i], solo[jobs[i]["prompt"]]) for i in keep]
    return vs_ctrl, vs_solo


def test_mixed_batch(request, candidate_server, recorder):
    """1 steered + >=8 unsteered; unsteered outputs unaffected by the steered neighbour."""
    prompts = list(client.PROMPTS)
    solo = {p: client.chat_tokens(candidate_server, p) for p in prompts}
    jobs = [{"prompt": prompts[0], "spec": SPECS["reflect"]}]
    jobs += [{"prompt": p} for p in prompts] + [{"prompt": prompts[0]}] * 3
    control = [{"prompt": jobs[0]["prompt"]}] + jobs[1:]
    vs_ctrl, vs_solo = _unsteered_equal(
        request, candidate_server, jobs, {0}, solo, control
    )
    bi = bool(request.config.getoption("--a2-batch-invariant"))
    recorder.add(
        "S4",
        batch_invariant=bi,
        batch_size=len(jobs),
        vs_control=vs_ctrl,
        vs_solo=vs_solo,
    )
    assert len(jobs) - 1 >= 8
    assert all(d is None for d in vs_ctrl), (
        f"unsteered rows differ from the control batch: {vs_ctrl}"
    )
    if bi:
        assert all(d is None for d in vs_solo), (
            f"batch-invariant mode, not equal to solo: {vs_solo}"
        )


def test_preempt_resume(
    request,
    server_env,
    candidate_python,
    qwen_snapshot,
    ranking_path,
    art_dir,
    recorder,
):
    """Tiny KV pool forces preemption with steered requests running alongside unsteered ones.

    Unsteered requests (which may be preempted and resumed) must match the control run.
    The metric counts preemptions across all requests; which one was preempted is not
    exposed, so the check is that preemptions occurred and no unsteered output changed.
    """
    args = _args(
        qwen_snapshot,
        ranking_path,
        "piecewise",
        ["--num-gpu-blocks-override", "160", "--max-num-seqs", "16"],
    )
    spec = SPECS["amplify"]
    prompts = list(client.PROMPTS)
    with serve(
        candidate_python, args, art_dir / "candidate_preempt.log", server_env
    ) as base:
        solo = {p: client.chat_tokens(base, p, max_tokens=256) for p in prompts}
        jobs = [{"prompt": p, "max_tokens": 256} for p in prompts] * 3
        jobs += [{"prompt": p, "spec": spec, "max_tokens": 256} for p in prompts] * 3
        steered = set(range(len(prompts) * 3, len(jobs)))
        control = [{"prompt": j["prompt"], "max_tokens": 256} for j in jobs]
        vs_ctrl, vs_solo = _unsteered_equal(request, base, jobs, steered, solo, control)
        with urllib.request.urlopen(base + "/metrics") as r:
            text = r.read().decode()
    pre = sum(
        float(ln.rsplit(" ", 1)[1])
        for ln in text.splitlines()
        if ln.startswith("vllm:num_preemptions_total")
    )
    bi = bool(request.config.getoption("--a2-batch-invariant"))
    recorder.add(
        "S5", batch_invariant=bi, preemptions=pre, vs_control=vs_ctrl, vs_solo=vs_solo
    )
    assert pre > 0, (
        "no preemption occurred: raise load or lower --num-gpu-blocks-override"
    )
    assert all(d is None for d in vs_ctrl), (
        f"unsteered outputs differ from the control run: {vs_ctrl}"
    )
    if bi:
        assert all(d is None for d in vs_solo), (
            f"batch-invariant mode, not equal to solo: {vs_solo}"
        )
