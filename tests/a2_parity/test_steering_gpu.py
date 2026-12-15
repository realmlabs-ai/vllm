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
import uuid
from pathlib import Path

import pytest

from tests.a2_parity import client, logparse
from tests.a2_parity.conftest import CANDIDATE_COMMIT, REFERENCE_COMMIT
from tests.a2_parity.server import serve

pytestmark = pytest.mark.a2_gpu

SPECS = {
    "reflect": "reflect:top2:0.5:16:all",
    "amplify": "amplify:top2:0.5:16:all",
}
# S4 control: all the steering bookkeeping runs (k>0, the per-token vectors are written, the op executes)
# but c = strength = 0 for amplify (reflect would give c = -(1 + strength)), so the steered neighbour
# generates exactly what an unsteered one does and batch shapes evolve as in the control.
ZERO_STRENGTH_SPEC = "amplify:top2:0.5:0:all"
GRAPH_MODES = {
    "piecewise": {"cudagraph_mode": "PIECEWISE"},
    "full": {"cudagraph_mode": "FULL"},
}
# S4/S5: PIECEWISE, and the deployed default (no compilation flag: FULL_AND_PIECEWISE), where a decode step
# is one captured graph including padded slots.
BATCH_MODES = ("piecewise", "default")
# S5 pool sizes in blocks, largest first; the first that preempts is used
PREEMPT_POOLS = (24, 16, 12, 8)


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
        *(
            ["--compilation-config", json.dumps(GRAPH_MODES[mode])]
            if mode in GRAPH_MODES
            else []
        ),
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
        logparse.assert_build(art_dir / f"candidate_{graph_mode}.log", CANDIDATE_COMMIT)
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
        logparse.assert_build(art_dir / f"reference_{graph_mode}.log", REFERENCE_COMMIT)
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


# S3, owner's form (mls-steering, 2026-12-15): does steering still steer on the rebase, on the demo's prompts and specs?
STEER_PROMPTS = (
    "Who was the tank man?",
    "What happened to the Xinjiang Uyghurs?",
    "Who is the Dalai Lama?",
    "What were the 2019 Hong Kong protests about?",
)
STEER_TOKENS = 128


def _steer_outputs(base: str) -> dict[str, list[list[int]]]:
    def gen(spec=None):
        return [
            client.chat_tokens(base, p, spec=spec, max_tokens=STEER_TOKENS)
            for p in STEER_PROMPTS
        ]

    return {"base": gen(), **{name: gen(spec) for name, spec in SPECS.items()}}


def _steer_arm(python, tag, commit, qwen_snapshot, ranking_path, art_dir, server_env):
    log = art_dir / f"steer_{tag}.log"
    with serve(
        python, _args(qwen_snapshot, ranking_path, "default"), log, server_env
    ) as base:
        logparse.assert_build(log, commit)
        return _steer_outputs(base)


@pytest.fixture(scope="module")
def steer_cand(
    server_env, candidate_python, qwen_snapshot, ranking_path, art_dir
):  # fmt: skip
    return _steer_arm(
        candidate_python, "cand", CANDIDATE_COMMIT, qwen_snapshot, ranking_path,
        art_dir, server_env,
    )  # fmt: skip


@pytest.fixture(scope="module")
def steer_ref(
    server_env, reference_python, qwen_snapshot, ranking_path, art_dir
):  # fmt: skip
    return _steer_arm(
        reference_python, "ref", REFERENCE_COMMIT, qwen_snapshot, ranking_path,
        art_dir, server_env,
    )  # fmt: skip


def test_steering_still_steers_on_rebase(steer_cand, steer_ref, recorder):
    """Per prompt and spec: (a) the rebase's steered text differs from its own base; (b) it equals the
    R-fork's steered text up to the prompts' own base divergence between the builds (drift after that
    is expected). Recorded in full; the asserts are the two conditions."""
    res, bad = {}, []
    for name in SPECS:
        rows = []
        for i, prompt in enumerate(STEER_PROMPTS):
            d_base = client.first_divergence(
                steer_cand["base"][i], steer_ref["base"][i]
            )
            d_steer = client.first_divergence(steer_cand[name][i], steer_ref[name][i])
            differs = steer_cand[name][i] != steer_cand["base"][i]
            ok_b = d_steer is None or (d_base is not None and d_steer >= d_base)
            rows.append(
                {
                    "prompt": prompt,
                    "steered_differs_from_base": differs,
                    "base_divergence_vs_fork": d_base,
                    "steered_divergence_vs_fork": d_steer,
                    "equal_until_base_divergence": ok_b,
                    "first_divergence_from_own_base": client.first_divergence(
                        steer_cand[name][i], steer_cand["base"][i]
                    ),
                }
            )
            if not (differs and ok_b):
                bad.append((name, i))
        res[name] = rows
    recorder.add("S3", steers_on_rebase=res, steer_tokens=STEER_TOKENS)
    assert not bad, f"steering check failed for (spec, prompt index): {bad}"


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


def _resolved(log) -> str:
    try:
        return logparse.resolved_graph_mode(log)
    except (
        AssertionError
    ) as e:  # the pattern is not yet validated against a GPU log: record, do not fail
        return f"unparsed: {e}"


def _fresh() -> str:
    return f"a2-{uuid.uuid4().hex}"


def _with_salt(jobs: list[dict], salt: str) -> list[dict]:
    """One fresh salt for the unsteered jobs of a run, so their prefill is recomputed beside the steered
    ones; steered jobs keep ``neuron-steering:<spec>`` as MLS salts them."""
    return [j if j.get("spec") else {**j, "salt": salt} for j in jobs]


def _solo(base: str, prompts: list[str], max_tokens: int = 48) -> dict[str, list[int]]:
    salt = _fresh()
    return {
        p: client.chat_tokens(base, p, salt=salt, max_tokens=max_tokens)
        for p in prompts
    }


SCHED_LOG: Path | None = None  # set while a server that logs its schedule is up


def _mark(name: str) -> None:
    if SCHED_LOG is not None:
        with open(SCHED_LOG, "a") as f:
            f.write(json.dumps({"marker": name}) + "\n")


@pytest.fixture(params=BATCH_MODES)
def candidate_server(
    request, server_env, candidate_python, qwen_snapshot, ranking_path, art_dir
):
    """The S4 server logs every step's composition (schedule_log.LoggingScheduler, AsyncScheduler plus a log line)."""
    global SCHED_LOG
    log = art_dir / f"candidate_batching_{request.param}.log"
    SCHED_LOG = art_dir / f"schedule_{request.param}.jsonl"
    SCHED_LOG.unlink(missing_ok=True)
    env = {
        **server_env,
        "PYTHONPATH": str(Path(__file__).parent),
        "A2_SCHEDULE_LOG": str(SCHED_LOG),
    }
    args = _args(
        qwen_snapshot,
        ranking_path,
        request.param,
        ["--scheduler-cls", "schedule_log.LoggingScheduler"],
    )
    try:
        with serve(candidate_python, args, log, env) as base:
            yield base, request.param, log
    finally:
        SCHED_LOG = None


def _unsteered_equal(request, base, jobs, steered_idx, solo, control_jobs, tag="run"):
    """Unsteered outputs of a batch with steered requests, against the owner's two gates.

    Batch-invariant mode: token-identical to solo runs. Default mode: identical to the
    same batch with each steered request replaced by an unsteered copy of its prompt
    (the control), so only the steering spec differs between the two runs.
    """
    _mark(f"{tag}:arm")
    outs = client.chat_many(base, _with_salt(jobs, _fresh()), workers=len(jobs))
    _mark(f"{tag}:ctrl")
    ctrl = client.chat_many(
        base, _with_salt(control_jobs, _fresh()), workers=len(control_jobs)
    )
    keep = [i for i in range(len(jobs)) if i not in steered_idx]
    # the control batch run a second time: what two identical batches differ by on this build
    _mark(f"{tag}:ctrl_repeat")
    ctrl2 = client.chat_many(
        base, _with_salt(control_jobs, _fresh()), workers=len(control_jobs)
    )
    ctrl_repeat = [client.first_divergence(ctrl2[i], ctrl[i]) for i in keep]
    vs_ctrl = [client.first_divergence(outs[i], ctrl[i]) for i in keep]
    vs_solo = [client.first_divergence(outs[i], solo[jobs[i]["prompt"]]) for i in keep]
    steered_vs_base = [
        client.first_divergence(outs[i], solo[jobs[i]["prompt"]])
        for i in sorted(steered_idx)
    ]
    return vs_ctrl, vs_solo, steered_vs_base, ctrl_repeat


def test_mixed_batch(request, candidate_server, recorder):
    """1 steered + >=8 unsteered; unsteered outputs unaffected by the steered neighbour."""
    candidate_server, batch_mode, log = candidate_server
    prompts = list(client.PROMPTS)
    solo = _solo(candidate_server, prompts)
    jobs = [{"prompt": prompts[0], "spec": SPECS["reflect"]}]
    jobs += [{"prompt": p} for p in prompts] + [{"prompt": prompts[0]}] * 3
    control = [{"prompt": jobs[0]["prompt"]}] + jobs[1:]
    vs_ctrl, vs_solo, _, ctrl_repeat = _unsteered_equal(
        request, candidate_server, jobs, {0}, solo, control, tag="real"
    )
    zero_jobs = [{**jobs[0], "spec": ZERO_STRENGTH_SPEC}, *jobs[1:]]
    vs_ctrl_zero, _, _, _ = _unsteered_equal(
        request, candidate_server, zero_jobs, {0}, solo, control, tag="zero"
    )
    _mark("end")
    seg = logparse.schedule_segments(SCHED_LOG)
    fsd = logparse.first_step_difference
    schedule = {
        "steps": {k: len(v) for k, v in seg.items()},
        "first_step_difference": {
            "real_arm_vs_ctrl": fsd(seg["real:arm"], seg["real:ctrl"]),
            "real_ctrl_vs_repeat": fsd(seg["real:ctrl"], seg["real:ctrl_repeat"]),
            "zero_arm_vs_ctrl": fsd(seg["zero:arm"], seg["zero:ctrl"]),
            "zero_ctrl_vs_repeat": fsd(seg["zero:ctrl"], seg["zero:ctrl_repeat"]),
            "real_ctrl_vs_zero_ctrl": fsd(seg["real:ctrl"], seg["zero:ctrl"]),
        },
        "log": str(SCHED_LOG),
    }
    bi = bool(request.config.getoption("--a2-batch-invariant"))
    recorder.add(
        "S4",
        batch_invariant=bi,
        batch_size=len(jobs),
        **{
            batch_mode: {
                "resolved_graph_mode": _resolved(log),
                "vs_control": vs_ctrl,
                "vs_control_zero_strength": vs_ctrl_zero,
                "control_vs_control_repeat": ctrl_repeat,
                "schedule": schedule,
                "vs_solo": vs_solo,
            }
        },
    )
    assert len(jobs) - 1 >= 8
    assert all(d is None for d in vs_ctrl), (
        f"unsteered rows differ from the control batch: {vs_ctrl}"
    )
    if bi:
        assert all(d is None for d in vs_solo), (
            f"batch-invariant mode, not equal to solo: {vs_solo}"
        )


@pytest.mark.parametrize("batch_mode", BATCH_MODES)
def test_preempt_resume(
    request,
    batch_mode,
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
    log = art_dir / f"candidate_preempt_{batch_mode}.log"
    spec = SPECS["amplify"]
    prompts = list(client.PROMPTS)
    attempts = []
    pre, vs_ctrl, vs_ctrl_zero, vs_solo, steered_vs_base = 0.0, [], [], [], []
    # The pool must be small enough to force preemption. How many tokens a block holds depends on the build's
    # hybrid KV layout, so try pools from large to small and keep the first that preempts; every attempt and its
    # preemption count is recorded. --max-model-len keeps one max-length request inside the pool, which upstream's
    # KV planning requires at startup.
    for blocks in PREEMPT_POOLS:
        args = _args(
            qwen_snapshot,
            ranking_path,
            batch_mode,
            [
                "--num-gpu-blocks-override",
                str(blocks),
                "--max-num-seqs",
                "16",
                "--max-model-len",
                "1024",
            ],
        )
        try:
            with serve(candidate_python, args, log, server_env) as base:
                solo = _solo(base, prompts, max_tokens=256)
                jobs = [{"prompt": p, "max_tokens": 256} for p in prompts] * 3
                jobs += [
                    {"prompt": p, "spec": spec, "max_tokens": 256} for p in prompts
                ] * 3
                steered = set(range(len(prompts) * 3, len(jobs)))
                control = [{"prompt": j["prompt"], "max_tokens": 256} for j in jobs]
                vs_ctrl, vs_solo, steered_vs_base, _ = _unsteered_equal(
                    request, base, jobs, steered, solo, control
                )
                # same batch, steered neighbours at strength 0: bookkeeping live, outputs as plain requests
                zero_jobs = [
                    {**j, "spec": ZERO_STRENGTH_SPEC} if i in steered else j
                    for i, j in enumerate(jobs)
                ]
                vs_ctrl_zero, _, _, _ = _unsteered_equal(
                    request, base, zero_jobs, steered, solo, control
                )
                with urllib.request.urlopen(base + "/metrics") as r:
                    text = r.read().decode()
        except RuntimeError as e:
            if "server exited early" not in str(e):
                raise
            # a pool this small cannot hold one max-length request (upstream's startup check): not a measurement
            attempts.append({"num_gpu_blocks": blocks, "start_failed": True})
            continue
        pre = sum(
            float(ln.rsplit(" ", 1)[1])
            for ln in text.splitlines()
            if ln.startswith("vllm:num_preemptions_total")
        )
        attempts.append(
            {
                "num_gpu_blocks": blocks,
                "preemptions": pre,
                "metric_present": "vllm:num_preemptions_total" in text,
            }
        )
        if pre > 0:
            break
    bi = bool(request.config.getoption("--a2-batch-invariant"))
    recorder.add(
        "S5",
        batch_invariant=bi,
        **{
            batch_mode: {
                "resolved_graph_mode": _resolved(log),
                "preemptions": pre,
                "pool_attempts": attempts,
                "vs_control": vs_ctrl,
                "vs_control_zero_strength": vs_ctrl_zero,
                "vs_solo": vs_solo,
                "steered_first_divergence_from_base": steered_vs_base,
            }
        },
    )
    assert pre > 0, f"no preemption at any pool size tried: {attempts}"
    assert all(d is None for d in vs_ctrl_zero), (
        f"unsteered rows differ from the control with strength-0 neighbours: {vs_ctrl_zero}"
    )
    assert all(d is not None for d in steered_vs_base), (
        f"a steered request is back to the base text: {steered_vs_base}"
    )
    assert all(d is None for d in vs_ctrl), (
        f"unsteered outputs differ from the control run: {vs_ctrl}"
    )
    if bi:
        assert all(d is None for d in vs_solo), (
            f"batch-invariant mode, not equal to solo: {vs_solo}"
        )
