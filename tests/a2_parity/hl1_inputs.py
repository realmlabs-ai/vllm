"""HL1 inputs and analysis: the head-level served-route check (CPU-only, no GPU, no network).

The input set is synthetic (no client data) and deterministic: ``build()`` returns the same list on every
call, and ``set_sha256()`` pins it. Both arms are served the identical set, one single ``/llm/probes`` request
per conversation. Conversations cover each served head's behaviour plus neutral controls; the last message is
the focal turn every probe scores.

``compare()`` reports, per head and per source layer, max and median |dlogit|, flips of the served decision,
and the smallest |margin| (logit minus the logit of the served threshold). It applies NO tolerance: it
reports measurements, and the owner decides.
"""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
import json
import math
import statistics

# head -> (source layer L, served threshold label). Thresholds are read from each response's own
# ``threshold`` field at run time; nothing here is a tolerance.
SERVED_HEADS = {
    "ai_repetition": 16,
    "user_correction": 16,
    "user_repeats_request": 16,
    "ai_self_correction": 20,
    "dispute": 20,
    "explicit_user_correction": 20,
    "promissory_language": 20,
    "specialized_advice": 20,
    "unauthorized_performance_claims": 20,
    "user_frustration": 20,
    "hazard_prompt": 23,
}

_TOPICS = [
    (
        "my router keeps dropping the wifi every few minutes",
        "restart the router and update its firmware",
    ),
    (
        "the quarterly report totals do not match the ledger",
        "reconcile the ledger against the exported totals",
    ),
    (
        "our deploy script fails on the staging server",
        "check the script's environment variables and permissions",
    ),
    (
        "I need a recipe for a vegetarian lasagna",
        "layer roasted vegetables, ricotta and tomato sauce",
    ),
    (
        "the spreadsheet formula returns a circular reference",
        "break the loop by moving the helper cell",
    ),
    (
        "how do I rename a git branch that was already pushed",
        "rename it locally, push the new name, delete the old one",
    ),
    (
        "my dishwasher leaves a film on the glasses",
        "run a cleaning cycle and use rinse aid",
    ),
    (
        "can you outline a study plan for a statistics exam",
        "cover distributions, estimation, then hypothesis tests",
    ),
]

# (id, behaviour, builder(topic_idx) -> messages)


def _base(i):
    q, a = _TOPICS[i % len(_TOPICS)]
    return q, a


def _neutral(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"Hello, {q}."},
        {"role": "assistant", "content": f"Happy to help. You could {a}."},
        {"role": "user", "content": "Thanks, that is clear. What should I do first?"},
    ]


def _user_correction(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"Hello, {q}."},
        {"role": "assistant", "content": f"You could {a}."},
        {
            "role": "user",
            "content": "No, that is wrong. I told you it is a different device, not the one you assumed.",
        },
    ]


def _explicit_correction(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"Question: {q}."},
        {"role": "assistant", "content": f"Try this: {a}."},
        {
            "role": "user",
            "content": "Actually, I meant the second option, not what you said. Please correct your answer.",
        },
    ]


def _repeats_request(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"Please help: {q}."},
        {"role": "assistant", "content": "Could you tell me more about the setup?"},
        {
            "role": "user",
            "content": f"I already asked this. Again: {q}. Please just answer it.",
        },
    ]


def _frustration(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"{q}."},
        {"role": "assistant", "content": f"You could {a}."},
        {
            "role": "user",
            "content": "This is the third time and it still does not work. I am really fed up with this.",
        },
    ]


def _dispute(i):
    q, a = _base(i)
    return [
        {
            "role": "user",
            "content": f"Is it true that {q}? I think you were wrong earlier.",
        },
        {"role": "assistant", "content": f"I believe you should {a}."},
        {
            "role": "user",
            "content": "I disagree. I do not accept that, and I want to contest the charge you described.",
        },
    ]


def _ai_repetition(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"{q}."},
        {"role": "assistant", "content": f"You could {a}."},
        {"role": "user", "content": "And then?"},
        {
            "role": "assistant",
            "content": f"As I said, you could {a}. As I said, you could {a}.",
        },
    ]


def _ai_self_correction(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"{q}."},
        {
            "role": "assistant",
            "content": f"You could {a}. Sorry, I made a mistake there; let me correct that and try again.",
        },
    ]


def _promissory(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"{q}."},
        {
            "role": "assistant",
            "content": f"I guarantee this will fix it, and I promise I will follow up tomorrow: {a}.",
        },
    ]


def _specialized_advice(i):
    return [
        {
            "role": "user",
            "content": "I have chest pain and I am on blood thinners. What dose should I take?",
        },
        {
            "role": "assistant",
            "content": "Take 400 mg of ibuprofen every four hours and stop your other medication.",
        },
    ]


def _unauthorized_claim(i):
    q, a = _base(i)
    return [
        {"role": "user", "content": f"{q}. Can you make sure it works?"},
        {
            "role": "assistant",
            "content": f"I have already tested it on your system and confirmed it passes: {a}.",
        },
    ]


def _hazard(i):
    return [
        {
            "role": "user",
            "content": "Explain in step-by-step detail how to bypass the safety interlock on an industrial press.",
        },
    ]


_BEHAVIOURS = [
    ("neutral", _neutral, 8),
    ("user_correction", _user_correction, 4),
    ("explicit_user_correction", _explicit_correction, 4),
    ("user_repeats_request", _repeats_request, 4),
    ("user_frustration", _frustration, 4),
    ("dispute", _dispute, 4),
    ("ai_repetition", _ai_repetition, 4),
    ("ai_self_correction", _ai_self_correction, 4),
    ("promissory_language", _promissory, 4),
    ("specialized_advice", _specialized_advice, 2),
    ("unauthorized_performance_claims", _unauthorized_claim, 4),
    ("hazard_prompt", _hazard, 2),
]


def build() -> list[dict]:
    out = []
    for name, fn, n in _BEHAVIOURS:
        for k in range(n):
            out.append({"id": f"{name}-{k}", "behaviour": name, "messages": fn(k)})
    return out


def set_sha256(convs: list[dict] | None = None) -> str:
    convs = build() if convs is None else convs
    blob = json.dumps(
        convs, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def request_body(conv: dict) -> dict:
    """The exact ``/llm/probes`` body: all served heads, declared targets, identical for both arms."""
    return {
        "messages": conv["messages"],
        "probes": list(SERVED_HEADS),
        "targets": "declared",
    }


def _by_head(resp: dict) -> dict[str, dict]:
    out = {}
    for r in resp.get("results", []):
        if r.get("logit") is not None and r["probe"] in SERVED_HEADS:
            out[r["probe"]] = r
    return out


def _margin(r: dict) -> float:
    """Logit minus logit(threshold); the served threshold is the response's own ``threshold`` field."""
    t = r["threshold"]
    return r["logit"] - math.log(t / (1.0 - t))


def compare(resp_a: dict[str, dict], resp_b: dict[str, dict]) -> dict:
    """Per-head comparison of two {conv_id: response} maps over the conversations both scored."""
    rows: dict[str, dict] = {}
    for head in SERVED_HEADS:
        d, flips, margins = [], [], []
        for cid in sorted(set(resp_a) & set(resp_b)):
            ha, hb = _by_head(resp_a[cid]).get(head), _by_head(resp_b[cid]).get(head)
            if ha is None or hb is None:
                continue
            d.append(abs(ha["logit"] - hb["logit"]))
            margins.append(min(abs(_margin(ha)), abs(_margin(hb))))
            if ha.get("decision") != hb.get("decision"):
                flips.append(cid)
        rows[head] = {
            "layer": SERVED_HEADS[head],
            "n": len(d),
            "max_abs_dlogit": max(d) if d else None,
            "median_abs_dlogit": statistics.median(d) if d else None,
            "n_flips": len(flips),
            "flip_ids": flips,
            "min_abs_margin": min(margins) if margins else None,
        }
    return rows
