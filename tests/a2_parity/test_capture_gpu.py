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
import gc
import json
import os
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tests.a2_parity import captures as cap
from tests.a2_parity import client, fixtures, logparse
from tests.a2_parity.conftest import (
    CANDIDATE_COMMIT,
    LLAMA_GRAPHSAFE,
    PROD_GRAPHSAFE,
    REFERENCE_COMMIT,
)
from tests.a2_parity.distance import cos_p1, rel_fro
from tests.a2_parity.server import assert_child_flags, http_json, serve

pytestmark = pytest.mark.a2_gpu

REL_FRO, COS_P1, HF_MARGIN_PP = 0.010, 0.999, 0.5


def _args(snapshot, root, mode, store_gb=2.0, apc=True, seqs=8, extra=()):
    """Prod passes no compilation flag: ``graph`` is the default mode, ``eager`` disables graphs."""
    return [
        "--model", snapshot, "--served-model-name", client.SERVED, "--dtype", "bfloat16",
        "--max-num-seqs", str(seqs), "--capture-consumers", f"filesystem:root={root}",
        "--capture-activation-cache-gb", str(store_gb),
        "--enable-prefix-caching" if apc else "--no-enable-prefix-caching",
        *(["--enforce-eager"] if mode == "eager" else []), *extra,
    ]  # fmt: skip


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


def token_ids(base: str, messages: list[dict]) -> list[int]:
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
    return list(out["tokens"])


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
            logparse.assert_build(
                art_dir / f"c1_{arm}.log",
                CANDIDATE_COMMIT if arm == "cand" else REFERENCE_COMMIT,
            )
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


def test_c1_post_block_equals_next_pre_attn(eager_arms, recorder):
    """Exact in-candidate identity post_block@L == pre_attn@(L+1)."""
    neq = []
    for name in ("short", "long"):
        rows = eager_arms["cand"][name].arrays
        for layer in cap.LAYERS:
            if (layer + 1, "pre_attn") in rows and not np.array_equal(
                rows[(layer, "post_block")], rows[(layer + 1, "pre_attn")]
            ):
                neq.append((name, layer))
    recorder.add("C1", post_block_eq_next_pre_attn_violations=neq)
    assert not neq, neq


def test_c1_distance_to_hf_no_worse_than_fork(
    eager_arms, qwen_snapshot, probes_dir, recorder
):
    """pre_attn@L vs hidden_states[L], post_block@L vs hidden_states[L+1], post_norm vs the last.

    post_attn and mlp_out have no HF definition in MLS and are compared to R-fork only.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(qwen_snapshot)
    hf = (
        AutoModelForCausalLM.from_pretrained(
            qwen_snapshot,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )  # device_map would need accelerate, absent from the env
    res, bad = {}, []
    try:
        for name in ("short", "long"):
            ids = tok.apply_chat_template(
                fixtures.hf_template_messages(fixtures.f1(probes_dir, name)),
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
                return_dict=True,  # transformers 5 would otherwise return a BatchEncoding
            )["input_ids"].to("cuda")
            with torch.no_grad():
                hs = [
                    h[0].float().cpu().numpy()
                    for h in hf(ids, output_hidden_states=True).hidden_states
                ]
            want = {}
            for layer in cap.LAYERS:
                want[(layer, "pre_attn")] = hs[layer]
                want[(layer, "post_block")] = hs[layer + 1]
            want[(31, "post_norm")] = hs[-1]
            for key, ref in want.items():
                if key == (31, "post_block"):
                    continue  # HF's last hidden state is already normed
                d = {
                    a: rel_fro(eager_arms[a][name].arrays[key], ref)
                    for a in ("cand", "fork")
                }
                res[f"{name}/{key[0]}_{key[1]}"] = d
                if (d["cand"] - d["fork"]) * 100 > HF_MARGIN_PP:
                    bad.append((name, key, d))
    finally:
        # a failed assertion keeps this frame alive through the traceback; the model
        # must not stay on the GPU or the next row finds it busy (g3r1: C2 refused)
        del hf
        gc.collect()
        torch.accelerator.empty_cache()
    recorder.add("C1", vs_hf=res)
    assert not bad, f"candidate further from HF than R-fork + {HF_MARGIN_PP}pp: {bad}"


def test_c2_graph_vs_eager(
    server_env, candidate_python, reference_python, qwen_snapshot, root, art_dir, probes_dir,
    graphsafe_flags, eager_arms, recorder,
):  # fmt: skip
    """Default graphs vs eager on the candidate; graph mode and capture sizes equal R-fork's."""
    res, bad, resolved = {}, [], {}
    for arm, py in (("cand", candidate_python), ("fork", reference_python)):
        log = art_dir / f"c2_graph_{arm}.log"
        with serve(
            py,
            _args(qwen_snapshot, root, "graph", extra=graphsafe_flags),
            log,
            server_env,
        ) as base:
            if arm == "cand":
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
        assert_child_flags(log, PROD_GRAPHSAFE, True)
        logparse.assert_build(
            log, CANDIDATE_COMMIT if arm == "cand" else REFERENCE_COMMIT
        )
        resolved[arm] = {
            "mode": logparse.resolved_graph_mode(log),
            "sizes": logparse.capture_sizes(log),
            "graph_summary": logparse.graph_summary(log),
        }
    recorder.add("C2", rel_fro=res, resolved=resolved)
    summaries = [resolved[a]["graph_summary"] for a in ("cand", "fork")]
    if all(
        summaries
    ):  # FULL sizes appear only here; record an absence, do not fail on it
        assert summaries[0] == summaries[1], f"CUDA graph summary differs: {summaries}"
    same = {k: [resolved[a][k] for a in ("cand", "fork")] for k in ("mode", "sizes")}
    assert all(v[0] == v[1] for v in same.values()), (
        f"graph mode or capture sizes differ between arms: {resolved}"
    )
    assert resolved["cand"]["mode"] == "FULL_AND_PIECEWISE", resolved
    assert not bad, (
        f"graph vs eager above {REL_FRO}: owner classification required: {bad}"
    )


CONCURRENCY = (
    tuple(  # odd sizes pad up to the next graph capture size; narrowed on a shared box
        int(x)
        for x in os.environ.get("A2_C3_CONCURRENCY", "1,2,3,5,8,17,33,64").split(",")
    )
)
GENERATED = 16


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
    """F5-style requests at concurrency 1..64 under graphs, each generating 16 tokens with generated
    positions captured, so padded decode graphs run too. Exact bounds.

    A row repeating at the same prompt position in another request is legitimate only when both
    requests share every token up to and including that position. Row counts must equal
    prompt + generated - 1 for every request: the last sampled token is never run through the
    model, so it has no row (matrix owner). Any other count is a violation, including a phantom
    extra row.
    """
    hooks = {"pre_attn": [17], "post_block": [16]}
    msgs = fixtures.f5_variants(probes_dir, max(CONCURRENCY))
    seen: dict[tuple, list[tuple[int, int]]] = {}
    viol = {
        "zero_rows": 0,
        "row_count": 0,
        "same_row_other_position": 0,
        "same_position_other_prefix": 0,
    }
    conventions = set()
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", seqs=64, extra=graphsafe_flags),
        art_dir / "c3.log",
        server_env,
    ) as base:
        toks = [token_ids(base, m) for m in msgs]
        for conc in CONCURRENCY:
            with ThreadPoolExecutor(conc) as ex:
                got = list(
                    ex.map(
                        lambda i, conc=conc: cap.capture(
                            base,
                            root,
                            f"c3-{conc}-{i}",
                            msgs[i],
                            hooks,
                            positions="all",
                            salt=f"c3-{conc}-{i}",
                            max_tokens=GENERATED,
                            extra={"min_tokens": GENERATED},
                        ),
                        range(conc),
                    )
                )
            for i, rows in enumerate(got):
                for k, a in rows.arrays.items():
                    viol["zero_rows"] += cap.zero_rows(a)
                    delta = a.shape[0] - len(toks[i]) - rows.completion_tokens
                    conventions.add(delta)
                    if rows.completion_tokens != GENERATED or delta != -1:
                        viol["row_count"] += 1
                    for pos, row in enumerate(a):
                        seen.setdefault((k, row.tobytes()), []).append((i, pos))
    for occ in seen.values():
        if len({pos for _, pos in occ}) > 1:
            viol["same_row_other_position"] += 1
        for (i, pa), (j, pb) in zip(occ, occ[1:]):
            if (
                pa == pb
                and i != j
                and pa < min(len(toks[i]), len(toks[j]))
                and toks[i][: pa + 1] != toks[j][: pb + 1]
            ):
                viol["same_position_other_prefix"] += 1
    recorder.add("C3", **viol, row_count_conventions=sorted(conventions))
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
    apc, store_gb, server_env, candidate_python, qwen_snapshot, root, art_dir, probes_dir, graphsafe_flags, recorder
):  # fmt: skip
    """Boundary from token ids: ``full`` = shared token prefix rounded down to the engine block size.

    Store and prefix cache on: rows in ``[0:full)`` bit-identical to A's, B's prefix-cache hits
    rise (the rows came from the cache), rows in ``[full:common)`` within 1.0%. Otherwise all
    shared rows ``[0:common)`` within 1.0%. Coverage is complete in every combination.
    """
    a_msgs, b_msgs = fixtures.f3_pair(probes_dir)
    hooks = {"post_block": [16], "pre_attn": [17]}
    name = "vllm:prefix_cache_hits_total"
    log = art_dir / f"c5_apc{int(apc)}_{store_gb}.log"
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", store_gb, apc, extra=graphsafe_flags),
        log,
        server_env,
    ) as base:
        ta, tb = token_ids(base, a_msgs), token_ids(base, b_msgs)
        a = cap.capture(base, root, f"c5a-{apc}-{store_gb}", a_msgs, hooks)
        h0 = metric(base, name)
        b = cap.capture(base, root, f"c5b-{apc}-{store_gb}", b_msgs, hooks)
        hits = metric(base, name) - h0
    common = next(
        (i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))
    )
    bs = logparse.block_size(log)
    full = common // bs * bs
    assert full > 0, (
        f"shared prefix ({common} tokens) is shorter than one block ({bs}); fix the fixture"
    )
    complete = all(v.shape[0] == len(tb) for v in b.arrays.values())
    exact = apc and store_gb > 0
    res = {
        "block_size": bs,
        "common_tokens": common,
        "full_shared": full,
        "prefix_hits_on_B": hits,
    }
    if exact:
        res["bit_identical_full_blocks"] = all(
            np.array_equal(b.arrays[k][:full], a.arrays[k][:full]) for k in b.arrays
        )
        res["rel_fro_after_boundary"] = {
            f"{k[0]}_{k[1]}": rel_fro(b.arrays[k][full:common], a.arrays[k][full:common]) for k in b.arrays
        } if common > full else {}  # fmt: skip
    else:
        res["rel_fro_shared"] = {
            f"{k[0]}_{k[1]}": rel_fro(b.arrays[k][:common], a.arrays[k][:common])
            for k in b.arrays
        }
    recorder.add("C5", **{f"apc{int(apc)}_store{store_gb}": res})
    assert complete, "coverage incomplete"
    if exact:
        assert hits > 0, "no prefix-cache hit on B: rows were not served from the cache"
        assert res["bit_identical_full_blocks"], res
        assert all(v <= REL_FRO for v in res["rel_fro_after_boundary"].values()), res
    else:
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
    with serve(
        candidate_python,
        _args(qwen_snapshot, root, "graph", extra=graphsafe_flags),
        art_dir / "c7.log",
        server_env,
    ) as base:
        bs = logparse.block_size(art_dir / "c7.log")
        ids = list(range(2000, 2000 + 2 * bs + 64))  # at least two full blocks to hit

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


def _cached(usage: dict) -> int:
    return int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def _cache_metrics(base: str) -> dict[str, float]:
    """Every prefix-cache or cached-token sample the server exports, by full sample name."""
    with urllib.request.urlopen(base + "/metrics") as r:
        lines = r.read().decode().splitlines()
    return {
        ln.rsplit(" ", 1)[0]: float(ln.rsplit(" ", 1)[1])
        for ln in lines
        if ln and not ln.startswith("#") and ("prefix_cache" in ln or "cached" in ln)
    }


def _complete(base, ids, salt=None):
    body = {"model": client.SERVED, "prompt": ids, "max_tokens": 1, "temperature": 0}
    if salt is not None:
        body["cache_salt"] = salt
    status, out = http_json(base + "/v1/completions", body)
    assert status == 200, out
    return _cached(out["usage"])


def _prefix_arm(
    python, commit, tag, qwen_snapshot, root, art_dir, probes_dir, server_env, flags
):
    """C5 and C7 on one production-configuration server through the client-visible oracle
    ``usage.prompt_tokens_details.cached_tokens`` plus a full cache-metric dump.

    Order: the oracle numbers that do not depend on capture files first (short two-block case and the
    salts), then the long F3 pair read exactly as MLS reads captures (immediately after the response).
    If a capture is incomplete at response time the server stays up while its files are re-stat'ed
    (``cap.diagnose``) and the request's own cached tokens are recorded, then the arm returns without rows.
    """
    a_msgs, b_msgs = fixtures.f3_pair(probes_dir)
    hooks = {"pre_attn": [17]}  # the only form production requests below the last layer
    unreserved = {
        "post_block": [16]
    }  # not graph-safe: the fork writes nothing, observed only
    log = art_dir / f"prefix_{tag}.log"
    args = _args(
        qwen_snapshot,
        root,
        "graph",
        2.0,
        True,
        extra=[*flags, "--enable-prompt-tokens-details"],
    )
    res: dict = {"capture_diagnosis": {}}
    with serve(python, args, log, server_env) as base:
        logparse.assert_build(log, commit)
        bs = res["block_size"] = logparse.block_size(log)
        res["identity"] = logparse.startup_identity(log)
        m = {"start": _cache_metrics(base)}
        ids = list(range(2000, 2000 + 2 * bs + 64))
        other_tail = ids[: 2 * bs] + list(range(9000, 9064))
        res["short_shared_prefix_cached_tokens"] = {
            "first": _complete(base, ids),
            "same_again": _complete(base, ids),
            "shared_two_blocks_other_tail": _complete(base, other_tail),
        }
        res["c7_cached_tokens"] = {
            "a_first": _complete(base, ids, "a"),
            "a_second": _complete(base, ids, "a"),
            "b": _complete(base, ids, "b"),
        }
        m["after_short_and_salts"] = _cache_metrics(base)
        ta, tb = token_ids(base, a_msgs), token_ids(base, b_msgs)
        rows, usage = {}, {}
        for key, msgs in (("A", a_msgs), ("B", b_msgs), ("A_again", a_msgs)):
            ctag = f"p{key.lower()}-{tag}"
            out = cap.request(base, root, ctag, msgs, {**hooks, **unreserved})
            usage[key] = _cached(out["usage"])
            m[f"after_{key}"] = _cache_metrics(base)
            try:
                rows[key] = cap.load(root, ctag, hooks)
            except Exception as e:  # incomplete at response time: record, keep the server up, look again
                res["capture_diagnosis"][key] = {
                    "error": repr(e)[:300],
                    "prompt_tokens": out["usage"].get("prompt_tokens"),
                    "cached_tokens": usage[key],
                    "files_over_time": cap.diagnose(root, ctag, hooks),
                }
            if key == "A":
                try:
                    post = cap.load(root, ctag, unreserved)
                    res["unreserved_post_block_16_equals_pre_attn_17"] = bool(
                        key in rows
                        and np.array_equal(
                            post.arrays[(16, "post_block")],
                            rows[key].arrays[(17, "pre_attn")],
                        )
                    )
                except Exception as e:
                    res["unreserved_post_block_16_equals_pre_attn_17"] = repr(e)[:200]
        res["cached_tokens"] = usage
        res["metrics_dump"] = m
    common = next(
        (i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb))
    )
    res.update(common_tokens=common, full_shared=common // bs * bs)
    if "A" in rows and "B" in rows:
        a, b, full = rows["A"], rows["B"], res["full_shared"]
        res["complete"] = all(v.shape[0] == len(tb) for v in b.arrays.values())
        res["bit_identical_full_blocks"] = all(
            np.array_equal(b.arrays[k][:full], a.arrays[k][:full]) for k in b.arrays
        )
        res["rel_fro_after_boundary"] = {
            f"{k[0]}_{k[1]}": rel_fro(
                b.arrays[k][full:common], a.arrays[k][full:common]
            )
            for k in b.arrays
        }
    return res


@pytest.fixture(scope="module")
def prefix_arms(
    server_env,
    candidate_python,
    reference_python,
    qwen_snapshot,
    root,
    art_dir,
    probes_dir,
    graphsafe_flags,
    recorder,
):
    out = {}
    for arm, py, commit in (
        ("cand", candidate_python, CANDIDATE_COMMIT),
        ("fork", reference_python, REFERENCE_COMMIT),
    ):
        out[arm] = _prefix_arm(
            py,
            commit,
            arm,
            qwen_snapshot,
            root,
            art_dir,
            probes_dir,
            server_env,
            graphsafe_flags,
        )
        recorder.add(
            "C5", **{f"prefix_oracle_{arm}": out[arm]}
        )  # one arm's failure must not discard the other's data
    return out


def test_c5_prefix_hit_oracle_matches_reference(prefix_arms):
    """Cached-token oracle on both arms: the rebase must behave like the R-fork: hit or miss alike, the same
    cached length if both hit, captures complete when MLS reads them, shared block rows bit-identical.
    A miss on both arms is recorded as such and is not a pass of "the cache serves hits"."""
    for arm, r in prefix_arms.items():
        assert not r["capture_diagnosis"], (
            f"{arm}: capture incomplete at response time: {r['capture_diagnosis']}"
        )
        assert r["complete"], f"{arm}: coverage incomplete"
        assert r["bit_identical_full_blocks"], f"{arm}: shared block rows differ"
        assert all(v <= REL_FRO for v in r["rel_fro_after_boundary"].values()), (
            arm,
            r["rel_fro_after_boundary"],
        )
    cand, fork = prefix_arms["cand"], prefix_arms["fork"]
    for key in ("B",):
        assert (cand["cached_tokens"][key] > 0) == (fork["cached_tokens"][key] > 0), (
            cand["cached_tokens"],
            fork["cached_tokens"],
        )
    sc, sf = (
        cand["short_shared_prefix_cached_tokens"],
        fork["short_shared_prefix_cached_tokens"],
    )
    assert (sc["same_again"] > 0) == (sf["same_again"] > 0), (sc, sf)
    if sc["same_again"] > 0:  # block sizes differ (576 vs 528): compare whole blocks
        in_blocks = lambda r, arm: {k: v // arm["block_size"] for k, v in r.items()}  # noqa: E731
        assert in_blocks(sc, cand) == in_blocks(sf, fork), (sc, sf)


def test_c7_salt_isolation_oracle_matches_reference(prefix_arms, recorder):
    """Salt isolation by cached tokens on both arms: another salt never sees a hit; same-salt hit behaviour
    matches the R-fork. If neither arm ever hits, the row is vacuous on this model and says so."""
    res = {a: r["c7_cached_tokens"] for a, r in prefix_arms.items()}
    vacuous = all(r["a_second"] == 0 for r in res.values())
    recorder.add("C7", salt_oracle=res, vacuous_no_hit_on_any_arm=vacuous)
    for arm, r in res.items():
        assert r["b"] == 0, f"{arm}: prefix-cache hit across salts: {r}"
    assert (res["cand"]["a_second"] > 0) == (res["fork"]["a_second"] > 0), res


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
    n = min(g.shape[0] for g in got + solo)
    own = [rel_fro(g[:n], so[:n]) for g, so in zip(got, solo)]
    # misrouted: closer to another request's solo rows than to its own (exact check)
    misrouted = sum(
        any(rel_fro(g[:n], solo[j][:n]) < own[i] for j in range(len(solo)) if j != i)
        for i, g in enumerate(got)
    )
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
    args = _args(
        snap,
        root,
        "graph",
        extra=[
            x
            for k in LLAMA_GRAPHSAFE.split(",")
            for x in ("--capture-graphsafe-key", k)
        ],
    )
    args[args.index(client.SERVED)] = "llama"
    hooks = {"pre_attn": [17], "mlp_out": [31]}  # inside the six graph-safe keys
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
    assert_child_flags(art_dir / "c16.log", LLAMA_GRAPHSAFE, False)
    log = (art_dir / "c16.log").read_text(errors="replace")
    rows = cap.load(root, "c16", hooks)
    recorder.add(
        "C16",
        rows=int(rows.arrays[(17, "pre_attn")].shape[0]),
        zero_rows=cap.zero_rows(rows.arrays[(17, "pre_attn")]),
        transformers_fallback="TransformersForCausalLM" in log,
    )
    assert "TransformersForCausalLM" not in log, (
        "Llama served via the Transformers fallback"
    )
    assert cap.zero_rows(rows.arrays[(17, "pre_attn")]) == 0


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
