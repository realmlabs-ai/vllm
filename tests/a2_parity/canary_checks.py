# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The C3 and streamed-chat checks of the managed-MLS test, against any live MLS URL.

``cd <this directory> && python canary_checks.py <mls_url> <out.json>`` (needs numpy; the other two files it
imports, ``c3_rows.py`` and ``hl1_inputs.py``, sit next to it) runs: the streamed chat with realm signals alone; 8 prompts through
``/llm/saes`` alone; then the same 8 concurrently with 8 ``/llm/probes`` and the streamed chat once more.
Passes when: rows = tokens and no row is empty; near-exact cross-prompt rows = 0 and asserted stale
rows = 0 (criterion of the capture owner, 2026-12-17); every probe returns 200; both chat streams
return 200 and ``[DONE]`` with at least one chunk carrying non-empty ``realm_signals``.
Exit 0 on pass, 1 on fail; the result is saved to ``out.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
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


RETRIES = {"admission_503": 0}
_LOCK = threading.Lock()


def post(url: str, body: dict, timeout: int = 900, attempts: int = 12):
    """POST JSON. An HTTP 503 (MLS's admission cap, ``LLM_SERVICE_EXTRACT_MAX_INFLIGHT``) is retried
    after a short pause and counted in ``RETRIES``; any other error, or the last 503, is raised."""
    data = json.dumps(body).encode()
    for attempt in range(attempts):
        req = urllib.request.Request(
            url, data=data, headers={"content-type": "application/json"}
        )
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code != 503 or attempt == attempts - 1:
                raise
            with _LOCK:
                RETRIES["admission_503"] += 1
            time.sleep(1.0 + 0.5 * attempt)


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
    return {"status": status, "done": done, "chunks_with_signals": with_signals}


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
        assert r.status == 200, r.status
        return json.load(r)


def probe(base: str, conv: dict) -> int:
    with post(base + "/llm/probes", H.request_body(conv)) as r:
        return r.status


def run(base: str, words: list[int] = PROMPT_WORDS) -> dict:
    base = base.rstrip("/")
    prompts = [C.make_prompt(100 + i, n) for i, n in enumerate(words)]
    chat_solo = stream_chat(base)
    alone_r = [saes(base, p) for p in prompts]
    alone, tokens = [C.rows_of(r) for r in alone_r], [r["tokens"] for r in alone_r]
    convs = H.build()[:8]
    with ThreadPoolExecutor(17) as ex:
        sae_f = [ex.submit(saes, base, p) for p in prompts]
        probe_f = [ex.submit(probe, base, c) for c in convs]
        chat_f = ex.submit(stream_chat, base)
        conc = [C.rows_of(f.result()) for f in sae_f]
        probe_status = [f.result() for f in probe_f]
        chat_conc = chat_f.result()
    stale = C.stale_rows([r for _, r in alone], [r for _, r in conc], tokens)
    structure = [C.structure_problems(n, r) for n, r in alone + conc]
    out = {
        "n_tokens": [n for n, _ in alone],
        "structure_ok": all(
            not s["missing_rows"] and not s["empty_rows"] for s in structure
        ),
        "n_stale": {k: len(v) for k, v in stale.items()},
        "stale": {k: v[:50] for k, v in stale.items()},
        "agreement": [C.agreement(a[1], c[1]) for a, c in zip(alone, conc)],
        "probe_status": probe_status,
        "chat_solo": chat_solo,
        "chat_concurrent": chat_conc,
        "retries": dict(RETRIES),
    }
    chats_ok = all(
        c["status"] == 200 and c["done"] and c["chunks_with_signals"] >= 1
        for c in (chat_solo, chat_conc)
    )
    out["pass"] = bool(
        out["structure_ok"]
        and not stale["near_exact"]
        and not stale["asserted"]
        and set(probe_status) == {200}
        and chats_ok
    )
    return out


def main(url: str, out_path: str) -> int:
    res = run(url)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=1)
    summary = {k: v for k, v in res.items() if k != "stale"}
    with open(out_path, "rb") as f:
        summary["result_sha256"] = hashlib.sha256(f.read()).hexdigest()
    print(json.dumps(summary, indent=1))
    print("PASS" if res["pass"] else "FAIL")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
