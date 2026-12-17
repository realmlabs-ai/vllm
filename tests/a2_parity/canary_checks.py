# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The C3 and streamed-chat checks of the managed-MLS test, against any live MLS URL, admission-cap aware.

``cd <this directory> && python canary_checks.py <mls_url> <out.json> [--min-saes-ok 4] [--min-saes-overlap 2]`` (needs numpy; the
other two files it imports, ``c3_rows.py`` and ``hl1_inputs.py``, sit next to it) runs: the streamed chat with
realm signals alone; 8 prompts through ``/llm/saes`` alone; then the same 8 concurrently with 8
``/llm/probes`` and the streamed chat once more.

MLS sheds extract requests above ``LLM_SERVICE_EXTRACT_MAX_INFLIGHT`` after a queue timeout (HTTP 503).
Nothing is retried; every call's outcome is recorded and the report states, for the concurrent SAE calls
and for the probes: submitted, ok, shed (503), other errors, the peak number in flight among all
submitted calls, and the peak overlap among the calls that succeeded (the concurrency actually achieved).

Passes when: at least ``--min-saes-ok`` (default 4) of the 8 concurrent SAE calls succeeded and the
successful ones overlapped by at least ``--min-saes-overlap`` (default 2) at some instant; at least 1 of the 8
concurrent probes returned 200, and every 200 probe response carries all requested heads with a non-null
``prob``; and for
all successful SAE responses rows = tokens with no empty row; near-exact cross-prompt rows = 0 and asserted
stale rows = 0 (capture owner's criterion, 2026-12-17; the stale search runs over the successful concurrent
responses against all alone rows); no probe or SAE error other than a 503 (503s are reported as shed and
are not gating; correlate them with the service journal); both chat streams return 200 and ``[DONE]`` with at
least one chunk carrying non-empty ``realm_signals``.
Exit 0 on pass, 1 on fail; the result is saved to ``out.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    import c3_rows as C
    import hl1_inputs as H
except ImportError:  # imported as a package module (tests)
    from tests.a2_parity import c3_rows as C
    from tests.a2_parity import hl1_inputs as H

SIGNAL = "qwen3_5_9b_base_l16_64k_topk50"
PROMPT_WORDS = [150, 300, 500, 700, 900, 1100, 1300, 1500]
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


def post(url: str, body: dict, timeout: int = 900):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def has_signals(obj) -> bool:
    if isinstance(obj, dict):
        return any(
            (k == "realm_signals" and bool(v)) or has_signals(v) for k, v in obj.items()
        )
    if isinstance(obj, list):
        return any(has_signals(v) for v in obj)
    return False


def stream_chat(base: str) -> dict:
    done, with_signals = False, 0
    try:
        with post(base + "/llm/v1/chat/completions", CHAT_BODY) as r:
            status = r.status
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                else:
                    with_signals += has_signals(json.loads(payload))
    except urllib.error.HTTPError as e:
        status = e.code
    return {"status": status, "done": done, "chunks_with_signals": with_signals}


def timed(fn, *args) -> dict:
    """Run ``fn``; record outcome code (HTTP status, or ``error``) and the call's start/end times."""
    t0 = time.monotonic()
    try:
        value, code = fn(*args), 200
    except urllib.error.HTTPError as e:
        value, code = None, e.code
    except Exception:  # noqa: BLE001 - recorded, gates as an other error
        value, code = None, "error"
    return {"code": code, "start": t0, "end": time.monotonic(), "value": value}


def saes(base: str, prompt: str) -> dict:
    body = {
        "prompt": prompt,
        "force_no_cache": True,
        "skip_first": False,
        "filter_max_density": False,
        "filter_garbage": False,
        "min_activation": 0.0,
        "return_signal": SIGNAL,
    }
    with post(base + "/llm/saes", body) as r:
        return json.load(r)


def probe(base: str, conv: dict) -> dict:
    with post(base + "/llm/probes", H.request_body(conv)) as r:
        return json.load(r)


def probe_complete(resp: dict) -> bool:
    """A 200 probe response must carry every requested head with a non-null ``prob``."""
    got = {r.get("probe") for r in resp.get("results", []) if r.get("prob") is not None}
    return set(H.SERVED_HEADS) <= got


def peak_overlap(calls: list[dict]) -> int:
    """Largest number of the given calls whose [start, end] intervals overlap at one instant."""
    events = sorted([(c["start"], 1) for c in calls] + [(c["end"], -1) for c in calls])
    cur = top = 0
    for _, d in events:
        cur += d
        top = max(top, cur)
    return top


def concurrency_report(calls: list[dict]) -> dict:
    ok = [c for c in calls if c["code"] == 200]
    return {
        "submitted": len(calls),
        "ok": len(ok),
        "shed_503": sum(c["code"] == 503 for c in calls),
        "other_errors": sum(c["code"] not in (200, 503) for c in calls),
        "peak_in_flight_submitted": peak_overlap(calls),
        "peak_overlap_ok": peak_overlap(ok),
    }


def run(
    base: str,
    words: list[int] = PROMPT_WORDS,
    min_saes_ok: int = 4,
    min_saes_overlap: int = 2,
) -> dict:
    base = base.rstrip("/")
    prompts = [C.make_prompt(100 + i, n) for i, n in enumerate(words)]
    chat_solo = stream_chat(base)
    alone_calls = [timed(saes, base, p) for p in prompts]
    alone_bad = [i for i, c in enumerate(alone_calls) if c["code"] != 200]
    convs = H.build()[:8]
    with ThreadPoolExecutor(17) as ex:
        sae_f = [ex.submit(timed, saes, base, p) for p in prompts]
        probe_f = [ex.submit(timed, probe, base, c) for c in convs]
        chat_f = ex.submit(stream_chat, base)
        sae_calls = [f.result() for f in sae_f]
        probe_calls = [f.result() for f in probe_f]
        chat_conc = chat_f.result()
    out = {
        "alone_failed_prompts": alone_bad,
        "saes_concurrent": concurrency_report(sae_calls),
        "probes_concurrent": concurrency_report(probe_calls),
        "chat_solo": chat_solo,
        "chat_concurrent": chat_conc,
        "min_saes_ok": min_saes_ok,
        "min_saes_overlap": min_saes_overlap,
        "probe_responses_incomplete": sum(
            1
            for c in probe_calls
            if c["code"] == 200 and not probe_complete(c["value"])
        ),
    }
    # rows checks over the prompts whose alone and concurrent calls both succeeded
    usable = [
        i
        for i in range(len(prompts))
        if i not in alone_bad and sae_calls[i]["code"] == 200
    ]
    alone = {i: C.rows_of(alone_calls[i]["value"]) for i in usable}
    conc = {i: C.rows_of(sae_calls[i]["value"]) for i in usable}
    stale = {"strict": [], "prefix": [], "asserted": [], "near_exact": []}
    if usable:
        tokens = [alone_calls[i]["value"]["tokens"] for i in usable]
        stale = C.stale_rows(
            [alone[i][1] for i in usable], [conc[i][1] for i in usable], tokens
        )
    structure = [C.structure_problems(*alone[i]) for i in usable] + [
        C.structure_problems(*conc[i]) for i in usable
    ]
    out.update(
        usable_prompts=usable,
        structure_ok=all(
            not s["missing_rows"] and not s["empty_rows"] for s in structure
        ),
        n_stale={k: len(v) for k, v in stale.items()},
        stale={k: v[:50] for k, v in stale.items()},
        agreement=[C.agreement(alone[i][1], conc[i][1]) for i in usable],
    )
    chats_ok = all(
        c["status"] == 200 and c["done"] and c["chunks_with_signals"] >= 1
        for c in (chat_solo, chat_conc)
    )
    reasons = []
    if out["saes_concurrent"]["ok"] < min_saes_ok:
        reasons.append("insufficient concurrent SAE coverage")
    if out["saes_concurrent"]["peak_overlap_ok"] < min_saes_overlap:
        reasons.append("insufficient concurrency overlap")
    if out["probes_concurrent"]["ok"] < 1:
        reasons.append("insufficient probe coverage")
    if out["probe_responses_incomplete"]:
        reasons.append("probe response content")
    if alone_bad:
        reasons.append("alone SAE calls failed")
    if (
        out["saes_concurrent"]["other_errors"]
        or out["probes_concurrent"]["other_errors"]
    ):
        reasons.append("errors other than 503")
    if not out["structure_ok"]:
        reasons.append("row structure")
    if stale["near_exact"] or stale["asserted"]:
        reasons.append("near-exact or asserted stale rows")
    if not chats_ok:
        reasons.append("streamed chat")
    out["fail_reasons"] = reasons
    out["pass"] = not reasons
    return out


def main(
    url: str, out_path: str, min_saes_ok: int = 4, min_saes_overlap: int = 2
) -> int:
    res = run(url, min_saes_ok=min_saes_ok, min_saes_overlap=min_saes_overlap)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    summary = {k: v for k, v in res.items() if k != "stale"}
    with open(out_path, "rb") as f:
        summary["result_sha256"] = hashlib.sha256(f.read()).hexdigest()
    print(json.dumps(summary, indent=1))
    print("PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    floor = int(args[args.index("--min-saes-ok") + 1]) if "--min-saes-ok" in args else 4
    over = (
        int(args[args.index("--min-saes-overlap") + 1])
        if "--min-saes-overlap" in args
        else 2
    )
    sys.exit(main(args[0], args[1], floor, over))
