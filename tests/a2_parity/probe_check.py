# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Score the HL1 conversation set through a live MLS and compare two saved passes.

``probe_check.py baseline <mls_url> <out.json>`` sends the 76 conversations one at a
time to ``<mls_url>/llm/probes`` (all served heads, ``force_no_cache``) and saves every
logit. ``probe_check.py compare <a.json> <b.json>`` prints, per head, flips, signed
mean, max |delta| and smallest margin, and exits 1 when a canary condition fails: any
flip, a head with |signed mean| > 0.03, or a max |delta| > 0.30 (a head between 0.25 and
0.30 passes and is named in the output). Run with ``python -P``.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

try:
    import hl1_inputs as H
except ImportError:  # imported as a package module (tests)
    from tests.a2_parity import hl1_inputs as H

MAX_BIAS, MAX_DELTA, NOTE_DELTA = 0.03, 0.30, 0.25


def baseline(url: str, out: str) -> None:
    raw = {}
    for conv in H.build():
        req = urllib.request.Request(
            url.rstrip("/") + "/llm/probes",
            data=json.dumps(H.request_body(conv)).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            raw[conv["id"]] = json.load(r)
    with open(out, "w") as f:
        json.dump({"set_sha256": H.set_sha256(), "responses": raw}, f)
    print(f"saved {len(raw)} responses to {out}")


def compare(a_path: str, b_path: str) -> int:
    a, b = (json.loads(Path(p).read_text()) for p in (a_path, b_path))
    assert a["set_sha256"] == b["set_sha256"], "different conversation sets"
    rows = H.compare(a["responses"], b["responses"])
    bad = []
    for head, r in rows.items():
        mean, mx, mg = r["mean_signed_dlogit"], r["max_abs_dlogit"], r["min_abs_margin"]
        print(
            f"{head:34} n={r['n']:3} flips={r['n_flips']} mean={mean:+.4f} max={mx:.4f}"
            f" margin={mg:.4f} unpaired={len(r['unpaired'])}"
            f" thr_mismatch={len(r['threshold_mismatch'])}"
        )
        if (
            r["n_flips"]
            or r["unpaired"]
            or r["threshold_mismatch"]
            or abs(r["mean_signed_dlogit"]) > MAX_BIAS
            or r["max_abs_dlogit"] > MAX_DELTA
        ):
            bad.append(head)
        elif mx > NOTE_DELTA:
            print(f"  note: {head} max |delta| {mx:.4f} is between 0.25 and 0.30")
    print("PASS" if not bad else f"FAIL: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    mode, *rest = sys.argv[1:]
    sys.exit(baseline(*rest) or 0 if mode == "baseline" else compare(*rest))
