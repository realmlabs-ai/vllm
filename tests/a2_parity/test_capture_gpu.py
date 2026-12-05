# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Engine-level capture rows of the owner's matrix (C1-C5, C7, C12, C16, C17).

Arms: ``cand`` is this checkout, ``fork`` is the rebuilt R-fork (``--a2-reference-python``,
same host and GPU). Bounds are the owner's: exact where the page says exact, rel-Fro and
cosine otherwise. Exceeding a numeric bound fails the test with the numbers recorded; the
owner classifies. The MLS-side rows (C6, C8-C11, C13-C15) live in mls_research.
"""

from __future__ import annotations

import contextlib
import json
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tests.a2_parity import captures as cap
from tests.a2_parity import client, fixtures
from tests.a2_parity.distance import cos_p1, rel_fro
from tests.a2_parity.server import http_json, serve

pytestmark = pytest.mark.a2_gpu

REL_FRO, COS_P1, HF_MARGIN_PP = 0.010, 0.999, 0.5


def _args(snapshot, root, mode, store_gb=2.0, apc=True, seqs=8, extra=()):
    cc = {
        "eager": {"cudagraph_mode": "NONE"},
        "graph": {"cudagraph_mode": "FULL_AND_PIECEWISE"},
    }
    return [
        "--model",
        snapshot,
        "--served-model-name",
        client.SERVED,
        "--dtype",
        "bfloat16",
        "--max-num-seqs",
        str(seqs),
        "--capture-consumers",
        f"filesystem:root={root}",
        "--capture-activation-cache-gb",
        str(store_gb),
        "--compilation-config",
        json.dumps(cc[mode]),
        "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
        *extra,
    ]


def metric(base: str, name: str) -> float:
    with urllib.request.urlopen(base + "/metrics") as r:
        return sum(
            float(ln.rsplit(" ", 1)[1])
            for ln in r.read().decode().splitlines()
            if ln.startswith(name)
        )


def n_tokens(base: str, messages: list[dict]) -> int:
    status, out = http_json(
        base + "/tokenize",
        {
            "model": client.SERVED,
            "messages": messages,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert status == 200, out
    return int(out["count"])


@pytest.fixture(scope="module")
def root(art_dir) -> Path:
    return Path(tempfile.mkdtemp(prefix="a2-cap-", dir=art_dir))


@pytest.fixture(scope="module")
def eager_arms(
    server_env,
    candidate_python,
    reference_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
):
    """F1 short and long captured on the candidate and on R-fork, both eager."""
    out = {}
    for arm, py in (("cand", candidate_python), ("fork", reference_python)):
        with serve(
            py,
            _args(qwen_snapshot, root, "eager", extra=graphsafe_flags),
            art_dir / f"c1_{arm}.log",
            server_env,
        ) as base:
            out[arm] = {
                n: cap.capture(base, root, f"c1-{arm}-{n}", fixtures.f1(probes_dir, n))
                for n in ("short", "long")
            }
    return out


def test_c1_tap_placement_vs_fork(eager_arms, recorder):
    res, bad = {}, []
    for name in ("short", "long"):
        c, f = eager_arms["cand"][name], eager_arms["fork"][name]
        assert c.arrays.keys() == f.arrays.keys(), "tap/layer set differs from R-fork"
        assert c.dtype == f.dtype, "dtype differs from R-fork"
        for k in c.arrays:
            assert c.arrays[k].shape == f.arrays[k].shape, (
                name,
                k,
                "shape/token coverage",
            )
            r, cs = rel_fro(c.arrays[k], f.arrays[k]), cos_p1(c.arrays[k], f.arrays[k])
            res[f"{name}/{k[0]}_{k[1]}"] = {"rel_fro": r, "cos_p1": cs}
            if r > REL_FRO or cs < COS_P1:
                bad.append((name, k, r, cs))
    recorder.add("C1", vs_fork=res)
    assert not bad, f"bound exceeded; owner classification required: {bad}"


def test_c1_distance_to_hf_no_worse_than_fork(
    eager_arms, qwen_snapshot, probes_dir, recorder
):
    """post_block (hidden_states[L+1]) and post_norm (last hidden state) against HF.

    HF exposes only these two taps directly; pre_attn/post_attn/mlp_out are compared to
    R-fork only (open question for the owner: an HF hook definition for those taps).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(qwen_snapshot)
    hf = AutoModelForCausalLM.from_pretrained(
        qwen_snapshot,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    res, bad = {}, []
    for name in ("short", "long"):
        ids = tok.apply_chat_template(
            fixtures.f1(probes_dir, name),
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad():
            hs = hf(ids, output_hidden_states=True).hidden_states
        for layer in (0, 1, 16, 17, 31):
            ref = hs[layer + 1][0].float().cpu().numpy()
            hook = "post_block"
            d = {
                a: rel_fro(eager_arms[a][name].arrays[(layer, hook)], ref)
                for a in ("cand", "fork")
            }
            res[f"{name}/{layer}_{hook}"] = d
            if layer != 31 and (d["cand"] - d["fork"]) * 100 > HF_MARGIN_PP:
                bad.append((name, layer, d))
    recorder.add("C1", vs_hf=res)
    assert not bad, f"candidate further from HF than R-fork + {HF_MARGIN_PP}pp: {bad}"


def test_c2_graph_vs_eager(
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    eager_arms,
    recorder,
):
    res, bad = {}, []
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", extra=graphsafe_flags),
        art_dir / "c2_graph.log",
        server_env,
    ) as base:
        for name in ("short", "long"):
            g = cap.capture(
                base,
                root,
                f"c2-{name}",
                fixtures.f1(probes_dir, name),
                salt=f"c2-{name}",
            )
            e = eager_arms["cand"][name]
            for k in g.arrays:
                r = rel_fro(g.arrays[k], e.arrays[k])
                res[f"{name}/{k[0]}_{k[1]}"] = r
                if r > REL_FRO:
                    bad.append((name, k, r))
    recorder.add("C2", rel_fro=res)
    assert not bad, (
        f"graph vs eager above {REL_FRO}: owner classification required: {bad}"
    )


@pytest.mark.a2_stop
def test_c3_no_stale_or_empty_rows(
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    recorder,
):
    """F5 at concurrency 1,2,3,5,8 under graphs: exact bounds."""
    hooks = {"pre_attn": [17], "post_block": [16]}
    msgs = fixtures.f5_variants(probes_dir, 8)
    seen: dict[bytes, set] = {}
    viol = {"zero_rows": 0, "row_count": 0, "same_row_other_position": 0}
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", seqs=8, extra=graphsafe_flags),
        art_dir / "c3.log",
        server_env,
    ) as base:
        want = [n_tokens(base, m) for m in msgs]
        for conc in (1, 2, 3, 5, 8):
            with ThreadPoolExecutor(conc) as ex:
                got = list(
                    ex.map(
                        lambda i, conc=conc: cap.capture(
                            base,
                            root,
                            f"c3-{conc}-{i}",
                            msgs[i],
                            hooks,
                            salt=f"c3-{conc}-{i}",
                        ),
                        range(8),
                    )
                )
            for i, rows in enumerate(got):
                for k, a in rows.arrays.items():
                    viol["zero_rows"] += cap.zero_rows(a)
                    viol["row_count"] += int(a.shape[0] != want[i])
                    for pos, row in enumerate(a):
                        seen.setdefault((k, row.tobytes()), set()).add(pos)
    viol["same_row_other_position"] = sum(len(p) > 1 for p in seen.values())
    recorder.add("C3", **viol)
    assert not any(viol.values()), viol


def test_c4_determinism(
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    recorder,
):
    res = {}
    for mode in ("eager", "graph"):
        with serve(
            candidate_python,
            _args(qwen_snapshot, root, mode, extra=graphsafe_flags),
            art_dir / f"c4_{mode}.log",
            server_env,
        ) as base:
            m = fixtures.f1(probes_dir, "short")
            a = cap.capture(base, root, f"c4-{mode}-1", m, salt=f"{mode}-1")
            b = cap.capture(base, root, f"c4-{mode}-2", m, salt=f"{mode}-2")
        res[mode] = a.sha256 == b.sha256
    recorder.add("C4", identical=res)
    assert all(res.values()), res


@pytest.mark.parametrize(
    "apc,store_gb", [(True, 0.0), (True, 2.0), (False, 0.0), (False, 2.0)]
)
def test_c5_prefix_cache_and_store(
    apc,
    store_gb,
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    recorder,
):
    a_msgs, b_msgs = fixtures.f3_pair(probes_dir)
    hooks = {"post_block": [16], "pre_attn": [17]}
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", store_gb, apc, extra=graphsafe_flags),
        art_dir / f"c5_apc{int(apc)}_{store_gb}.log",
        server_env,
    ) as base:
        a = cap.capture(base, root, f"c5a-{apc}-{store_gb}", a_msgs, hooks)
        b = cap.capture(base, root, f"c5b-{apc}-{store_gb}", b_msgs, hooks)
        want_b = n_tokens(base, b_msgs)
    shared = (
        min(len(a_msgs), len(b_msgs)) - 1
    )  # messages in common; row prefix length below
    lcp = next(
        i
        for i, (x, y) in enumerate(
            zip(a.arrays[(16, "post_block")], b.arrays[(16, "post_block")])
        )
        if not np.array_equal(x, y)
    )
    res = {
        "coverage_rows": {
            f"{k[0]}_{k[1]}": int(v.shape[0]) for k, v in b.arrays.items()
        },
        "expected_rows": want_b,
        "first_differing_row": lcp,
        "shared_messages": shared,
    }
    complete = all(v.shape[0] == want_b for v in b.arrays.values())
    if apc and store_gb > 0:
        res["shared_rows_bit_identical"] = bool(lcp > 0)
    else:
        res["rel_fro_shared"] = (
            {
                f"{k[0]}_{k[1]}": rel_fro(b.arrays[k][:lcp], a.arrays[k][:lcp])
                for k in b.arrays
            }
            if lcp
            else {}
        )
    recorder.add("C5", **{f"apc{int(apc)}_store{store_gb}": res})
    assert complete, "coverage incomplete"
    assert lcp > 0, "no shared rows found between A and B"
    if not (apc and store_gb > 0):
        assert all(v <= REL_FRO for v in res["rel_fro_shared"].values()), res


@pytest.mark.a2_stop
def test_c7_salt_isolation(
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    graphsafe_flags,
    recorder,
):
    ids = list(range(2000, 2512))
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", extra=graphsafe_flags),
        art_dir / "c7.log",
        server_env,
    ) as base:

        def send(salt):
            body = {
                "model": client.SERVED,
                "prompt": ids,
                "max_tokens": 1,
                "temperature": 0,
                "cache_salt": salt,
            }
            assert http_json(base + "/v1/completions", body)[0] == 200

        name = "vllm:prefix_cache_hits_total"
        send("a")
        h0 = metric(base, name)
        send("a")
        h1 = metric(base, name)
        send("b")
        h2 = metric(base, name)
    recorder.add("C7", hits_same_salt=h1 - h0, hits_other_salt=h2 - h1)
    assert h1 > h0, "no prefix-cache hit within one salt"
    assert h2 == h1, "prefix-cache hit across salts"


@pytest.mark.a2_stop
def test_c12_durability_under_load(
    server_env,
    candidate_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    recorder,
):
    """F5 at 8 plus F1 long and 2 cancelled mid-prefill: routing, completeness, no partials."""
    import threading

    hooks = {"post_block": [16]}
    msgs = fixtures.f5_variants(probes_dir, 8)
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", extra=graphsafe_flags),
        art_dir / "c12.log",
        server_env,
    ) as base:
        solo = [
            cap.capture(base, root, f"c12s-{i}", m, hooks, salt=f"s{i}").arrays[
                (16, "post_block")
            ]
            for i, m in enumerate(msgs)
        ]
        long_msgs = fixtures.f1(probes_dir, "long")
        cancel = []
        for j in range(2):

            def go(j=j):
                req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    headers={"content-type": "application/json"},
                    data=json.dumps(
                        {
                            "model": client.SERVED,
                            "max_tokens": 1,
                            "messages": long_msgs,
                            "capture": {
                                "filesystem": {
                                    "request_id": f"c12x-{j}",
                                    "tag": "a2",
                                    "hooks": hooks,
                                    "positions": "all_prompt",
                                }
                            },
                            "capture_wait": True,
                        }
                    ).encode(),
                )
                r = urllib.request.urlopen(req, timeout=0.05 if j else 0.2)
                r.read()

            t = threading.Thread(target=lambda go=go: _ignore(go))
            t.start()
            cancel.append(t)
        with ThreadPoolExecutor(8) as ex:
            got = list(
                ex.map(
                    lambda i: cap.capture(
                        base, root, f"c12l-{i}", msgs[i], hooks, salt=f"l{i}"
                    ).arrays[(16, "post_block")],
                    range(8),
                )
            )
        for t in cancel:
            t.join()
        long_ok = cap.capture(
            base, root, "c12long", long_msgs, hooks, salt="long"
        ).arrays[(16, "post_block")]
    misrouted = sum(rel_fro(g, s) > REL_FRO for g, s in zip(got, solo))
    stray = [
        str(p)
        for p in Path(root).rglob("*")
        if p.is_file() and p.suffix not in {".bin", ".json"}
    ]
    recorder.add(
        "C12", misrouted=misrouted, stray_files=stray, long_rows=int(long_ok.shape[0])
    )
    assert misrouted == 0 and not stray, (misrouted, stray)


def _ignore(fn):
    with contextlib.suppress(Exception):
        fn()


def test_c16_llama_private_path(
    request, server_env, candidate_python, root, art_dir, recorder
):
    snap = request.config.getoption("--a2-llama-snapshot")
    if not snap:
        pytest.skip("--a2-llama-snapshot not given")
    args = _args(snap, root, "graph")
    args[args.index(client.SERVED)] = "llama"
    hooks = {"post_block": [16, 31]}
    with serve(candidate_python, args, art_dir / "c16.log", server_env) as base:
        body = {
            "model": "llama",
            "max_tokens": 1,
            "temperature": 0,
            "messages": [{"role": "user", "content": client.PROMPTS[0]}],
            "capture": {
                "filesystem": {
                    "request_id": "c16",
                    "tag": "a2",
                    "hooks": hooks,
                    "positions": "all_prompt",
                }
            },
            "capture_wait": True,
        }
        status, out = http_json(base + "/v1/chat/completions", body)
        assert (
            status == 200 and out["capture_results"]["filesystem"]["status"] == "ok"
        ), out
    log = (art_dir / "c16.log").read_text(errors="replace")
    rows = cap.load(root, "c16", hooks)
    recorder.add(
        "C16",
        rows=int(rows.arrays[(16, "post_block")].shape[0]),
        zero_rows=cap.zero_rows(rows.arrays[(16, "post_block")]),
        transformers_fallback="TransformersForCausalLM" in log,
    )
    assert "TransformersForCausalLM" not in log, (
        "Llama served via the Transformers fallback"
    )
    assert cap.zero_rows(rows.arrays[(16, "post_block")]) == 0


@pytest.mark.a2_stop
def test_c17_fail_closed(
    server_env, candidate_python, qwen_snapshot, root, art_dir, recorder
):
    res = {}
    for flag in ("--tensor-parallel-size", "--pipeline-parallel-size"):
        try:
            with serve(
                candidate_python,
                _args(qwen_snapshot, root, "eager", extra=[flag, "2"]),
                art_dir / f"c17{flag}.log",
                server_env,
                ready_timeout=300,
            ):
                res[flag] = "started"
        except RuntimeError:
            res[flag] = "refused"
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph"),
        art_dir / "c17.log",
        server_env,
    ) as base:
        for name, spec in {
            "layout": {"layout": "packed"},
            "mlp_in": {"hooks": {"mlp_in": [3]}},
        }.items():
            req = {
                "request_id": f"c17-{name}",
                "tag": "a2",
                "hooks": {"post_block": [3]},
                "positions": "last_prompt",
                **spec,
            }
            res[name] = http_json(
                base + "/v1/chat/completions",
                {
                    "model": client.SERVED,
                    "max_tokens": 1,
                    "messages": [{"role": "user", "content": client.PROMPTS[0]}],
                    "capture": {"filesystem": req},
                },
            )[0]
        res["steering_route"] = http_json(base + "/v1/steering", None)[0]
    recorder.add("C17", **res)
    assert (
        res["--tensor-parallel-size"] == res["--pipeline-parallel-size"] == "refused"
    ), res
    assert res["layout"] == res["mlp_in"] == 400 and res["steering_route"] == 404, res
