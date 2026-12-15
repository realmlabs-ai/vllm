# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Head-level served-route check (HL1): logits and decisions of the 11 served MLS heads per arm.

Follow-up requested by piotrm-mls (2026-12-14). For each arm (candidate, R-fork) the production-flag
Qwen child is served, a LOCAL MLS process (llm capability only, no SAE, no PII, no live service) is
pointed at it with ``VLLM_HS_URL`` and the pinned ``MLS_Probes`` revision, and the identical synthetic
conversation set (``hl1_inputs``) is scored with one ``/llm/probes`` request per conversation:

- ``alone``: sequential single requests; ``alone_repeat``: the same again (repeat jitter);
- ``concurrent``: the same requests eight at a time (single requests that co-batch in the child; the
  child's max ``vllm:num_requests_running`` is recorded so the batching is evidenced, not assumed).

Compared per head: candidate vs R-fork (alone), and each arm's alone vs alone_repeat and alone vs
concurrent. Reported: max and median |dlogit|, decision flips, smallest |margin|. No tolerance is set.
Served thresholds are the code thresholds of the pinned MLS (``LLM_SERVICE_THRESHOLDS_FILE`` points at a
file that does not exist, so no runtime thresholds file applies).

Environment: ``A2_MLS_BIN`` (the ``ml-service`` script of the private MLS env) and ``A2_MLS_PROBES_REV``
(full sha of the MLS_Probes revision) must be set, and the model snapshot must live in a hub cache
(``.../hub/models--Qwen--Qwen3.5-9B/snapshots/<rev>``) so the child can serve ``Qwen/Qwen3.5-9B`` offline;
a local snapshot path would make ``/v1/models`` ``root`` a path and MLS refuses to score.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.a2_parity import hl1_inputs as H
from tests.a2_parity import logparse
from tests.a2_parity.conftest import CANDIDATE_COMMIT, REFERENCE_COMMIT
from tests.a2_parity.server import free_port, http_json, serve
from tests.a2_parity.test_capture_gpu import _args

pytestmark = pytest.mark.a2_gpu

MODEL_ID = "Qwen/Qwen3.5-9B"
WORKERS = 16  # concurrent pass: every conversation sent COPIES times, WORKERS at a time
COPIES = 3
MIN_IN_FLIGHT = 3  # most requests the scheduler must have in one step, else the concurrent floor is invalid
BOOTS = 2


@contextlib.contextmanager
def _mls(mls_bin: str, child_base: str, hub: str, probes_rev: str, log: Path):
    port = free_port()
    env = {
        **os.environ,
        "REALM_ML_CAPABILITIES": "llm",
        "LLM_SERVICE_MODEL_SELECT": "qwen_3_5",
        "LLM_SERVICE_HIDDENS_BACKEND": "vllm",
        "VLLM_HS_URL": child_base,
        "LLM_SERVICE_PROBES_REPO": "realmlabs-ai/MLS_Probes",
        "LLM_SERVICE_PROBES_REVISION": probes_rev,
        "LLM_SERVICE_THRESHOLDS_FILE": str(log.with_name("no-such-thresholds.json")),
        "ML_SERVICE_HOST": "127.0.0.1",
        "ML_SERVICE_PORT": str(port),
        "HF_HUB_CACHE": hub,
        "HF_HUB_OFFLINE": "1",
        "REALM_ML_DICT_SYNC": "0",
        "PYTHONSAFEPATH": "1",
    }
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
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"MLS exited early (rc={proc.returncode}); see {log}"
                )
            try:
                with urllib.request.urlopen(base + "/healthz", timeout=5):
                    break
            except Exception:
                time.sleep(2)
        else:
            raise TimeoutError(f"MLS not ready in 600s; see {log}")
        yield base
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


WARMUP = {
    "id": "warmup",
    "messages": [
        {"role": "user", "content": "What is a good way to learn to play chess?"},
        {"role": "assistant", "content": "Start with tactics puzzles and play slowly."},
        {"role": "user", "content": "Thanks."},
    ],
}


def _score(mls: str, conv: dict, spans: list | None = None) -> dict:
    t0 = time.time()
    status, out = http_json(mls + "/llm/probes", H.request_body(conv), timeout=600)
    if spans is not None:
        spans.append((t0, time.time()))
    assert status == 200, (conv["id"], status, out)
    got = {r["probe"] for r in out.get("results", []) if r.get("logit") is not None}
    assert got >= set(H.SERVED_HEADS), (conv["id"], sorted(set(H.SERVED_HEADS) - got))
    return out


def _overlap(spans: list[tuple[float, float]]) -> int:
    """Max number of requests in flight at once, from their start/end times."""
    ev = sorted([(a, 1) for a, _ in spans] + [(b, -1) for _, b in spans])
    cur = top = 0
    for _, d in ev:
        cur += d
        top = max(top, cur)
    return top


def _pass(mls: str, convs: list[dict], workers: int) -> tuple[dict[str, dict], dict]:
    spans: list[tuple[float, float]] = []
    with ThreadPoolExecutor(workers) as ex:
        outs = list(ex.map(lambda c: _score(mls, c, spans), convs))
    cache = {
        json.dumps(o.get("versions", {}).get("cache"), sort_keys=True) for o in outs
    }
    return {c["id"]: o for c, o in zip(convs, outs)}, {
        "max_overlapping_requests": _overlap(spans),
        "versions_cache": sorted(cache),
    }


def _mark(path: Path, name: str) -> None:
    with open(path, "a") as f:
        f.write(json.dumps({"marker": name}) + "\n")


def _copies(convs: list[dict]) -> list[dict]:
    return [dict(c, id=f"{c['id']}#{k}") for k in range(COPIES) for c in convs]


def _boot(
    arm,
    py,
    commit,
    convs,
    mls_bin,
    probes_rev,
    hub,
    snap_args,
    art_dir,
    server_env,
    boot,
):
    log = art_dir / f"hl1_{arm}_boot{boot}.log"
    sched = art_dir / f"hl1_{arm}_boot{boot}.schedule.jsonl"
    env = {
        **server_env,
        "HF_HUB_CACHE": hub,
        "PYTHONPATH": str(Path(__file__).parent),
        "A2_SCHEDULE_LOG": str(sched),
    }
    args = [*snap_args, "--scheduler-cls", "schedule_log.LoggingScheduler"]
    with serve(py, args, log, env) as child:
        logparse.assert_build(log, commit)
        with _mls(
            mls_bin, child, hub, probes_rev, art_dir / f"hl1_mls_{arm}_boot{boot}.log"
        ) as mls:
            _score(
                mls, WARMUP
            )  # loads the model, tokenizer and probes; not in any pass
            status, models = http_json(child + "/v1/models")
            assert status == 200, models
            res = {}
            info = {"v1_models_root": [m.get("root") for m in models.get("data", [])]}
            for name, cs, workers in (
                ("alone", convs, 1),
                ("alone_repeat", convs, 1),
                ("concurrent", _copies(convs), WORKERS),
            ):
                _mark(sched, name)
                res[name], info[name] = _pass(mls, cs, workers)
            seg = logparse.schedule_segments(sched)
            info["max_requests_in_one_step"] = {
                k: max((len(st) for st in v), default=0) for k, v in seg.items()
            }
            info["identity"] = logparse.startup_identity(log)
            res["info"] = info
    return res


@pytest.fixture(scope="module")
def hl1_arms(
    server_env,
    candidate_python,
    reference_python,
    qwen_snapshot,
    graphsafe_flags,
    art_dir,
):
    mls_bin = os.environ.get("A2_MLS_BIN")
    probes_rev = os.environ.get("A2_MLS_PROBES_REV")
    if not (mls_bin and probes_rev):
        pytest.skip("A2_MLS_BIN / A2_MLS_PROBES_REV not set")
    snap = Path(qwen_snapshot).resolve()
    assert snap.parents[1].name == "models--Qwen--Qwen3.5-9B", snap
    hub = str(snap.parents[2])
    convs = H.build()
    root = Path(tempfile.mkdtemp(prefix="a2-cap-hl1-", dir=art_dir))
    snap_args = _args(MODEL_ID, root, "graph", extra=graphsafe_flags)
    out = {"cand": {}, "fork": {}}
    # boot-major order: boot k of both arms before boot k+1, so each arm's two boots are not adjacent
    for boot in range(1, BOOTS + 1):
        for arm, py, commit in (
            ("cand", candidate_python, CANDIDATE_COMMIT),
            ("fork", reference_python, REFERENCE_COMMIT),
        ):
            out[arm][f"boot{boot}"] = _boot(
                arm,
                py,
                commit,
                convs,
                mls_bin,
                probes_rev,
                hub,
                snap_args,
                art_dir,
                server_env,
                boot,
            )
    out["_set_sha256"] = H.set_sha256(convs)
    out["_convs"] = convs
    return out


def _vs_copies(alone: dict, conc: dict) -> dict:
    """Each concurrent copy against the alone response of its conversation."""
    return H.compare({k: alone[k.split("#")[0]] for k in conc}, conc)


def test_hl1_head_level_served_route(hl1_arms, recorder):
    arms = {a: hl1_arms[a] for a in ("cand", "fork")}
    boots = [f"boot{k}" for k in range(1, BOOTS + 1)]
    thin = [
        (a, b, n)
        for a in arms
        for b in boots
        if (n := arms[a][b]["info"]["max_requests_in_one_step"].get("concurrent", 0))
        < MIN_IN_FLIGHT
    ]
    recorder.add(
        "HL1",
        set_sha256=hl1_arms["_set_sha256"],
        n_conversations=len(hl1_arms["_convs"]),
        # variation sources kept apart: fresh boot, repeat in one boot, concurrent requests, other build
        cross_build_alone={
            b: H.compare(arms["cand"][b]["alone"], arms["fork"][b]["alone"])
            for b in boots
        },
        boot_to_boot_alone={
            a: H.compare(arms[a]["boot1"]["alone"], arms[a]["boot2"]["alone"])
            for a in arms
        },
        repeat_alone={
            a: {
                b: H.compare(arms[a][b]["alone"], arms[a][b]["alone_repeat"])
                for b in boots
            }
            for a in arms
        },
        concurrent_vs_alone={
            a: {
                b: _vs_copies(arms[a][b]["alone"], arms[a][b]["concurrent"])
                for b in boots
            }
            for a in arms
        },
        run_info={a: {b: arms[a][b]["info"] for b in boots} for a in arms},
        raw={
            a: {
                b: {c: H.raw_logits(r) for c, r in arms[a][b].items() if c != "info"}
                for b in boots
            }
            for a in arms
        },
        workers=WORKERS,
        copies=COPIES,
        min_in_flight=MIN_IN_FLIGHT,
        mode="local MLS (llm only, no SAE/PII) per arm and boot, graph mode, prefix caching as in production (on), served thresholds = code thresholds of the pinned MLS, no tolerance",
    )
    assert not thin, (
        f"concurrent floor invalid (max requests in one scheduler step < {MIN_IN_FLIGHT}): {thin}"
    )
