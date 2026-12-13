# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Fixtures, options and artifact recording for the A2 parity suite.

GPU tests are marked ``a2_gpu`` and skip when no CUDA device is present, so the
CPU self-checks run anywhere. Nothing here downloads weights: pass cached snapshot paths.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.a2_parity import budget, env, matrix, server

# Production Qwen child (GH200 prod command line, matrix owner 2026-12-06): 17/20/21 pre_attn, the final-block PII
# taps at layer 31, and pre_attn at every layer 1-31 for lens_streaming: 37 keys (three repeat). Llama gets the six.
PROD_GRAPHSAFE = ",".join(
    [
        "17:pre_attn",
        "20:pre_attn",
        "21:pre_attn",
        "31:post_norm",
        "31:post_attn",
        "31:mlp_out",
    ]
    + [f"{layer}:pre_attn" for layer in range(1, 32)]
)
# The build under test. Defaults to the frozen A1 candidate; the rebase validation sets A2_CANDIDATE_SHA.
CANDIDATE_COMMIT = os.environ.get(
    "A2_CANDIDATE_SHA", "0c0162f9546ec5b8834570153ba274d9ca1cc9d4"
)
REFERENCE_COMMIT = "4760baf306cf"  # R-fork build
LLAMA_GRAPHSAFE = (
    "17:pre_attn,20:pre_attn,21:pre_attn,31:post_norm,31:post_attn,31:mlp_out"
)


def pytest_addoption(parser):
    g = parser.getgroup("a2")
    g.addoption("--a2-artifact-dir", default="a2-artifacts")
    g.addoption(
        "--a2-model-snapshot",
        default=None,
        help="path of the cached Qwen3.5-9B HF snapshot directory",
    )
    g.addoption(
        "--a2-llama-snapshot",
        default=None,
        help="path of the cached Llama-3.1-8B-Instruct snapshot directory",
    )
    g.addoption("--a2-ranking", default=None, help="steer_v2.json (pin by sha256)")
    g.addoption("--a2-gate", default=None, help="gate_v2.json (pin by sha256)")
    g.addoption(
        "--a2-reference-python",
        default=None,
        help="interpreter of the reference (4760baf) build's venv, same GPU type",
    )
    g.addoption(
        "--a2-candidate-python",
        default=None,
        help="interpreter of the candidate build's venv (default: this one)",
    )
    g.addoption(
        "--a2-probes-dir", default=None, help="mls_research deploy/probes (fixture F1)"
    )
    g.addoption(
        "--a2-graphsafe-keys",
        default=PROD_GRAPHSAFE,
        help="comma list for --capture-graphsafe-key (prod Qwen child: 37 keys)",
    )
    g.addoption(
        "--a2-batch-invariant",
        action="store_true",
        help="serve with VLLM_BATCH_INVARIANT=1 (needed for exact cross-batch equality)",
    )
    g.addoption(
        "--a2-mls-url", default=None, help="live MLS URL for the dev_check wrapper"
    )
    g.addoption(
        "--a2-child-url", default=None, help="vLLM child URL for the dev_check wrapper"
    )


def pytest_configure(config):
    art = Path(config.getoption("--a2-artifact-dir")).resolve()
    os.environ.setdefault("A2_BUDGET_FILE", str(art / "budget.jsonl"))
    config.addinivalue_line("markers", "a2_gpu: needs a CUDA GPU and cached weights")
    config.addinivalue_line(
        "markers", "a2_stop: exact-bound row; a failure ends the run"
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    stop = call.excinfo is not None and call.excinfo.errisinstance(
        (budget.BudgetExhausted, budget.GpuNotIdle)
    )
    if rep.failed and stop:
        item.session.shouldstop = f"{call.excinfo.value}: the run stops here"
    if rep.when == "call" and rep.failed and "a2_stop" in item.keywords:
        item.session.shouldstop = (
            f"exact-bound row failed: {item.nodeid}; send to the owner"
        )


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    if _has_cuda():
        return
    skip = pytest.mark.skip(reason="no CUDA device (A2 GPU case)")
    for it in items:
        if "a2_gpu" in it.keywords:
            it.add_marker(skip)


@pytest.fixture(autouse=True)
def _busy_interval(request):
    """Every GPU case is a busy interval; the run stops when the budget is spent."""
    if "a2_gpu" not in request.keywords or not _has_cuda():
        yield
        return
    try:
        budget.check()
    except budget.BudgetExhausted as e:
        pytest.exit(str(e), returncode=4)
    # a case that starts no server of its own (op test, HF reference) must still not run on a GPU
    # that other work holds; when our own server is already up its interval is open and covers us
    with budget.interval(
        request.node.nodeid, idle_check=budget.active_intervals() == 0
    ):
        yield


class Recorder:
    def __init__(self, art_dir: Path):
        self.art_dir = art_dir
        self.rows: dict[str, dict] = {}

    def add(self, case_id: str, **fields):
        assert case_id in matrix.BY_ID, f"unknown case {case_id}"
        self.rows.setdefault(case_id, {}).update(fields)


@pytest.fixture(scope="session")
def art_dir(request) -> Path:
    p = Path(request.config.getoption("--a2-artifact-dir")).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture(scope="session")
def recorder(request, art_dir):
    rec = Recorder(art_dir)
    yield rec
    extra = {
        k: v
        for k, v in {
            "ranking": request.config.getoption("--a2-ranking"),
            "gate": request.config.getoption("--a2-gate"),
        }.items()
        if v and Path(v).is_file()
    }
    payload = {
        "budget": budget.status(),
        "budget_ledger": str(budget.ledger_path()),
        "fingerprint": env.fingerprint(extra_files=extra),
        "cases": rec.rows,
        "sampler_mode": {
            "VLLM_USE_FLASHINFER_SAMPLER": server.SAMPLER_FLASHINFER,
            "ninja_on_arm_path": False,
            "meaning": "FlashInfer top-p/top-k sampling disabled for both arms",
        },
        "batch_invariant": bool(request.config.getoption("--a2-batch-invariant")),
    }
    for opt, key in (
        ("--a2-model-snapshot", "qwen3_5_9b"),
        ("--a2-llama-snapshot", "llama_3_1_8b"),
    ):
        snap = request.config.getoption(opt)
        if snap and Path(snap).is_dir():
            payload.setdefault("models", {})[key] = env.model_identity(snap)
    digest = env.write_artifact(art_dir, "a2_run.json", payload)
    (art_dir / "a2_run.json.sha256").write_text(digest + "\n")


@pytest.fixture(scope="session")
def candidate_python(request):
    return (
        request.config.getoption("--a2-candidate-python")
        or __import__("sys").executable
    )


@pytest.fixture(scope="session")
def server_env(request) -> dict[str, str]:
    return (
        {"VLLM_BATCH_INVARIANT": "1"}
        if request.config.getoption("--a2-batch-invariant")
        else {}
    )


@pytest.fixture(scope="session")
def reference_python(request):
    py = request.config.getoption("--a2-reference-python")
    if not py:
        pytest.skip("--a2-reference-python not given")
    return py


def require_opt(request, name: str):
    v = request.config.getoption(name)
    if not v:
        pytest.skip(f"{name} not given")
    return v


@pytest.fixture(scope="session")
def probes_dir(request):
    return require_opt(request, "--a2-probes-dir")


@pytest.fixture(scope="session")
def graphsafe_flags(request, ranking_path):
    """The production Qwen child's capture and steering flags: graph-safe keys and the ranking."""
    keys = [k for k in request.config.getoption("--a2-graphsafe-keys").split(",") if k]
    flags = [x for k in keys for x in ("--capture-graphsafe-key", k)]
    return [*flags, "--neuron-steering-ranking", ranking_path]


@pytest.fixture(scope="session")
def qwen_snapshot(request):
    return require_opt(request, "--a2-model-snapshot")


@pytest.fixture(scope="session")
def ranking_path(request):
    return require_opt(request, "--a2-ranking")


def dump(obj) -> str:
    return json.dumps(obj, sort_keys=True)
