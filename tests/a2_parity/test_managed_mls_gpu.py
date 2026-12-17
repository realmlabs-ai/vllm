# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""C3 and HL1 with the MLS service in managed mode and the deployed streaming consumers live.

MLS (``ml-service`` of a clean checkout of the deployed commit) starts and supervises its own vLLM
child exactly as on ``mls2``: ``sae_streaming`` and ``lens_streaming`` consumers pushing to the
service, 34 graph-safe keys, prefix caching, CUDA graphs. The child runs under the arm's python
(``VLLM_CHILD_PYTHON``); the consumers come from ``VLLM_CHILD_ENV_PYTHONPATH`` so no venv is changed.

Per arm (``fixed`` = candidate venv plus ``A2_FIXED_TREE``; ``fork`` = the R-fork):

* C3: 8 distinct prompts of 200-2,000 tokens through ``/llm/saes`` (``force_no_cache``) alone, then all 8
  at once together with 8 concurrent ``/llm/probes``. Required: row count = token count, no empty row,
  no concurrent row matching another prompt's alone rows better than its own. The agreement with the
  alone rows is recorded for the build comparison (``c3_compare``).
* HL1: the 76 conversations through ``/llm/probes`` one at a time, saved for ``probe_check compare``.

Inputs (environment): ``A2_MLS_MANAGED_BIN`` (the ``ml-service`` script), ``A2_STREAMING_MLS`` (checkout,
for ``integrations/vllm_streaming`` and ``src`` on the child's path), ``A2_STREAMING_SITE``,
``A2_MLS_PROBES_REV``, ``A2_FIXED_TREE``.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.a2_parity import c3_rows as C
from tests.a2_parity import hl1_inputs as H
from tests.a2_parity import probe_check
from tests.a2_parity.server import free_port, http_json
from tests.a2_parity.test_streaming_start_gpu import ARMS, _arm_python_and_path

pytestmark = pytest.mark.a2_gpu

SIGNAL = "qwen3_5_9b_base_l16_64k_topk50"
PROMPT_WORDS = [150, 300, 500, 700, 900, 1100, 1300, 1500]
GRAPHSAFE = "17:pre_attn,20:pre_attn,21:pre_attn"


def managed_env(python, front, art_dir, tag, qwen_snapshot, ranking):
    """Environment of one managed ``ml-service`` boot, and its port."""
    mls_tree = os.environ["A2_STREAMING_MLS"]
    site = os.environ["A2_STREAMING_SITE"]
    port, child_port = free_port(), free_port()
    tmp = Path(tempfile.mkdtemp(prefix=f"a2-mls-{tag}-", dir=art_dir))
    hub = str(Path(qwen_snapshot).resolve().parents[2])
    child_path = os.pathsep.join(
        [*front, f"{mls_tree}/integrations/vllm_streaming", f"{mls_tree}/src", site]
    )
    gate = tmp / "steering-gate.json"
    # MLS refuses a steering ranking without a gate; this inert one (never trips) is a stand-in
    # because steering requests are not exercised here.
    gate.write_text(
        json.dumps(
            {
                "layer": 1,
                "pos": 0,
                "mu": [0.0] * 4096,
                "sd": [1.0] * 4096,
                "w": [0.0] * 4096,
                "b": 0.0,
                "thr": 1e9,
            }
        )
    )
    env = {
        **os.environ,
        "REALM_ML_CAPABILITIES": "llm",
        "LLM_SERVICE_MODEL_SELECT": "qwen_3_5",
        "LLM_SERVICE_HIDDENS_BACKEND": "vllm",
        "VLLM_CHILD_MANAGED": "1",
        "VLLM_CHILD_PYTHON": python,
        "VLLM_CHILD_PORT": str(child_port),
        "VLLM_CHILD_GPUS": "0",
        "VLLM_CHILD_GPU_MEM_UTILS": os.environ.get("A2_STREAMING_UTIL", "0.39"),
        "VLLM_CHILD_MAX_MODEL_LEN": "16384",
        "VLLM_CHILD_MAX_MODEL_LENS": "262144",
        "VLLM_CHILD_MAX_NUM_SEQS": "64",
        "VLLM_CHILD_STARTUP_TIMEOUT": "1500",
        "VLLM_CHILD_EXIT_ON_DEATH": "1",
        "VLLM_CHILD_ACTIVATION_CACHE_GB": "2",
        "VLLM_CHILD_ENABLE_PREFIX_CACHING": "1",
        "VLLM_CHILD_CAPTURE_ROOT": str(tmp / "caps"),
        "VLLM_CHILD_PII_CAPTURE": "1",
        "VLLM_CHILD_ENV_PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "VLLM_CHILD_ENV_PYTHONPATH": child_path,
        "VLLM_CHILD_GRAPHSAFE_KEYS": GRAPHSAFE,
        "LLM_SERVICE_SAE_STREAM_ADDR": f"ipc://{tmp}/sae.sock",
        "LLM_SERVICE_LENS_STREAM_ADDR": f"ipc://{tmp}/lens.sock",
        "LLM_SERVICE_LOAD_LENSES": os.environ.get("A2_LOAD_LENSES", "false"),
        "LLM_SERVICE_PROMPT_SIGNALS": "none",
        "LLM_SERVICE_SIGNAL_WHITELIST": SIGNAL,
        "LLM_SERVICE_PROBES_REPO": "realmlabs-ai/MLS_Probes",
        "LLM_SERVICE_PROBES_REVISION": os.environ["A2_MLS_PROBES_REV"],
        "LLM_SERVICE_THRESHOLDS_FILE": str(tmp / "no-such-thresholds.json"),
        "LLM_SERVICE_NEURON_STEERING_RANKING": ranking,
        "LLM_SERVICE_NEURON_STEERING_GATE": str(gate),
        "ML_SERVICE_HOST": "127.0.0.1",
        "ML_SERVICE_PORT": str(port),
        "HF_HUB_CACHE": hub,
        "HF_HUB_OFFLINE": "1",
        "REALM_ML_DICT_SYNC": "0",
        "PYTHONSAFEPATH": "1",
        "A2_INSTR_LOG": str(art_dir / f"managed_{tag}.instr.jsonl"),
    }
    return env, port


@contextlib.contextmanager
def _managed_mls(python, front, art_dir, tag, qwen_snapshot, ranking):
    mls_bin = os.environ["A2_MLS_MANAGED_BIN"]
    env, port = managed_env(python, front, art_dir, tag, qwen_snapshot, ranking)
    log = art_dir / f"managed_mls_{tag}.log"
    with open(log, "wb") as fh:
        proc = subprocess.Popen(
            [mls_bin],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 1800
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"MLS exited early (rc={proc.returncode}); see {log}"
                )
            try:
                with urllib.request.urlopen(base + "/healthz", timeout=5):
                    break
            except Exception:
                time.sleep(3)
        else:
            raise TimeoutError(f"MLS not ready in 1800s; see {log}")
        yield base
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        _stop_child(env["VLLM_CHILD_PORT"])


def _child_pgids(port: str) -> set[int]:
    """Process groups of the vLLM child serving ``--port <port>`` (the supervisor gives it its own)."""
    out = set()
    for d in Path("/proc").glob("[0-9]*"):
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if (
                "vllm.entrypoints.openai.api_server" in argv
                and argv[argv.index("--port") + 1] == port
            ):
                out.add(os.getpgid(int(d.name)))
        except (OSError, ValueError, IndexError, ProcessLookupError):
            continue
    return out


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _stop_child(port: str) -> None:
    """Stop the managed child of this boot by its process group; it outlives a SIGTERM to MLS."""
    for pgid in _child_pgids(port):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = time.time() + 120
        while _group_alive(pgid) and time.time() < deadline:
            time.sleep(1)
        if _group_alive(pgid):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
            time.sleep(3)
        assert not _group_alive(pgid), f"child group {pgid} (port {port}) did not stop"


def _saes(mls: str, prompt: str) -> dict:
    status, out = http_json(
        mls + "/llm/saes",
        {
            "prompt": prompt,
            "force_no_cache": True,
            "skip_first": False,
            "filter_max_density": False,
            "filter_garbage": False,
            "min_activation": 0.0,
            "return_signal": SIGNAL,
        },
        timeout=900,
    )
    assert status == 200, (status, str(out)[:300])
    return out


def _probe(mls: str, conv: dict) -> int:
    status, out = http_json(mls + "/llm/probes", H.request_body(conv), timeout=900)
    assert status == 200, (status, str(out)[:300])
    return status


CHAT_BODY = {
    "model": "qwen_3_5",
    "messages": [
        {
            "role": "user",
            "content": "Explain in three sentences how a bicycle stays upright.",
        }
    ],
    "stream": True,
    "max_tokens": 64,
    "temperature": 0,
    "realm_return_signals": SIGNAL,
    "realm_force_no_cache": True,
}


def _has_signals(obj) -> bool:
    if isinstance(obj, dict):
        return any(
            (k == "realm_signals" and bool(v)) or _has_signals(v)
            for k, v in obj.items()
        )
    if isinstance(obj, list):
        return any(_has_signals(v) for v in obj)
    return False


def _stream_chat(mls: str) -> dict:
    """The streamed chat with realm signals (sae_streaming in global mode during generation)."""
    req = urllib.request.Request(
        mls + "/llm/v1/chat/completions",
        data=json.dumps(CHAT_BODY).encode(),
        headers={"content-type": "application/json"},
    )
    done = False
    with_signals = 0
    with urllib.request.urlopen(req, timeout=900) as r:
        status = r.status
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                continue
            with_signals += _has_signals(json.loads(payload))
    return {"status": status, "done": done, "chunks_with_signals": with_signals}


def _child_cmdline() -> dict:
    """The running child's command line (the process carrying both streaming consumers)."""
    for d in Path("/proc").glob("[0-9]*"):
        try:
            argv = (d / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if any(a.startswith("sae_streaming:") for a in argv):
            return {
                "has_sae_streaming": True,
                "has_lens_streaming": any(
                    a.startswith("lens_streaming:") for a in argv
                ),
                "graphsafe_keys": argv.count("--capture-graphsafe-key"),
            }
    return {
        "has_sae_streaming": False,
        "has_lens_streaming": False,
        "graphsafe_keys": 0,
    }


def _c3(mls: str) -> dict:
    prompts = [C.make_prompt(100 + i, n) for i, n in enumerate(PROMPT_WORDS)]
    alone_r = [_saes(mls, p) for p in prompts]
    alone = [C.rows_of(r) for r in alone_r]
    tokens = [r["tokens"] for r in alone_r]
    chat_alone = _stream_chat(mls)
    convs = H.build()[:8]
    with ThreadPoolExecutor(17) as ex:
        sae_f = [ex.submit(_saes, mls, p) for p in prompts]
        probe_f = [ex.submit(_probe, mls, c) for c in convs]
        chat_f = ex.submit(_stream_chat, mls)
        conc = [C.rows_of(f.result()) for f in sae_f]
        probe_status = [f.result() for f in probe_f]
        chat_conc = chat_f.result()
    structure = [C.structure_problems(n, rows) for n, rows in alone]
    structure_c = [C.structure_problems(n, rows) for n, rows in conc]
    stale = C.stale_rows([r for _, r in alone], [r for _, r in conc], tokens)
    return {
        "n_tokens": [n for n, _ in alone],
        "alone_structure": structure,
        "concurrent_structure": structure_c,
        "stale": {k: v[:50] for k, v in stale.items()},
        "n_stale": {k: len(v) for k, v in stale.items()},
        "n_stale_rows": len(stale["asserted"]),
        "agreement": [C.agreement(a[1], c[1]) for a, c in zip(alone, conc)],
        "probe_status": probe_status,
        "chat_alone": chat_alone,
        "chat_concurrent": chat_conc,
    }


@pytest.mark.parametrize("arm", [a for a in ARMS if a != "cand"])
def test_managed_mls_c3_and_hl1_with_consumers_live(
    arm, request, qwen_snapshot, ranking_path, art_dir, recorder
):
    if not (
        os.environ.get("A2_MLS_MANAGED_BIN") and os.environ.get("A2_MLS_PROBES_REV")
    ):
        pytest.skip("A2_MLS_MANAGED_BIN / A2_MLS_PROBES_REV not set")
    python, front = _arm_python_and_path(arm, request)
    out: dict = {"arm": arm}
    try:
        with _managed_mls(
            python, front, art_dir, arm, qwen_snapshot, ranking_path
        ) as mls:
            _saes(mls, "Warm up the managed service.")
            out["child_cmdline"] = _child_cmdline()
            out["c3"] = _c3(mls)
            hl1 = art_dir / f"managed_hl1_{arm}.json"
            probe_check.baseline(mls, str(hl1))
            out["hl1_file"] = hl1.name
    finally:
        text = (art_dir / f"managed_mls_{arm}.log").read_text(errors="replace")
        out["egress_failures"] = text.count("egress processing failed")
        recorder.add("C3_MANAGED", **{arm: out})
    c3 = out["c3"]
    assert out["egress_failures"] == 0, out
    assert all(
        not s["missing_rows"] and not s["empty_rows"]
        for s in c3["alone_structure"] + c3["concurrent_structure"]
    ), c3
    assert c3["n_stale_rows"] == 0, c3
    assert set(c3["probe_status"]) == {200}, c3
    for k in ("chat_alone", "chat_concurrent"):
        ch = c3[k]
        assert ch["status"] == 200 and ch["done"] and ch["chunks_with_signals"] >= 1, c3
    cl = out["child_cmdline"]
    assert cl == {
        "has_sae_streaming": True,
        "has_lens_streaming": True,
        "graphsafe_keys": 34,
    }, cl
