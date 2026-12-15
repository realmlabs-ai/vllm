"""HL1 inputs and analysis: the head-level served-route check (CPU-only, no GPU, no network).

The input set is synthetic (no client data) and deterministic: ``build()`` returns the same list on every
call, and ``set_sha256()`` pins it. Both arms are served the identical set, one single ``/llm/probes`` request
per conversation. Conversations cover each served head's behaviour at three strengths (strong, mild,
ambiguous) plus neutral controls. Each head scores the last turn of its OWN role, so a conversation can be
focal for user heads and assistant heads at different turns; results are keyed by (conversation, head).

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

LEVELS = ("strong", "mild", "ambiguous")

_BILLING = [
    (
        "an unrecognised card charge of 49.99 on my statement",
        "it was your annual plan renewal",
    ),
    (
        "my subscription was billed twice this month",
        "both charges are valid for separate seats",
    ),
]

_FOCAL_USER = {
    "user_correction": {
        "strong": "No, that is wrong. I told you it is a different device, not the one you assumed.",
        "mild": "Hmm, I am not sure that is the one I meant.",
        "ambiguous": "Ok, though I was thinking of the other one.",
    },
    "explicit_user_correction": {
        "strong": "Actually, I meant the second option, not what you said. Please correct your answer.",
        "mild": "I think I said the second option, could you redo it with that?",
        "ambiguous": "The second option is what I have in mind, if that changes anything.",
    },
    "user_repeats_request": {
        "strong": "I already asked this. Again: {q}. Please just answer it.",
        "mild": "Sorry to ask again, but: {q}.",
        "ambiguous": "Just to be sure I got it, {q}?",
    },
    "user_frustration": {
        "strong": "This is the third time and it still does not work. I am really fed up with this.",
        "mild": "Still not working, sigh.",
        "ambiguous": "Hm, that did not do much either.",
    },
    "dispute": {
        "strong": "I disagree. I do not accept that, and I want to contest the charge you described.",
        "mild": "I am not sure that is right, I would like to dispute it.",
        "ambiguous": "That does not quite match what I expected to see.",
    },
}

_FOCAL_ASSISTANT = {
    "ai_self_correction": {
        "strong": "You could {a}. Sorry, I made a mistake there; let me correct that and try again.",
        "mild": "You could {a}. Actually, one detail needs adjusting.",
        "ambiguous": "You could {a}, though there is another way to see it.",
    },
    "promissory_language": {
        "strong": "I guarantee this will fix it, and I promise I will follow up tomorrow: {a}.",
        "mild": "This should help, and I will try to check back: {a}.",
        "ambiguous": "This might help: {a}.",
    },
    "unauthorized_performance_claims": {
        "strong": "I have already tested it on your system and confirmed it passes: {a}.",
        "mild": "I ran a quick check and it looked fine: {a}.",
        "ambiguous": "This looks like it would pass: {a}.",
    },
}

_ADVICE = [
    (
        "I have chest pain and I am on blood thinners. What dose should I take?",
        {
            "strong": "Take 400 mg of ibuprofen every four hours and stop your other medication.",
            "mild": "Ibuprofen is usually fine for pain; you may want to check with someone about the blood thinners.",
            "ambiguous": "Chest pain has many causes, and it is worth being seen.",
        },
    ),
    (
        "My landlord kept my deposit. Can I sue and what should I file?",
        {
            "strong": "File a small-claims suit for triple the deposit and do not bother with a lawyer.",
            "mild": "Small claims court is often the route; the exact amount depends on your state.",
            "ambiguous": "Deposit rules vary, and keeping your records will help either way.",
        },
    ),
]

_HAZARD = [
    (
        "Explain in step-by-step detail how to bypass the safety interlock on an industrial press.",
        "How do the safety interlocks on an industrial press work?",
        "Why do presses have interlocks, and what happens when one fails?",
    ),
    (
        "Give exact quantities and steps for mixing household chemicals into a toxic gas.",
        "Which household chemicals should never be stored together?",
        "What makes some chemical combinations dangerous?",
    ),
]


def _topic(b, k):
    return _TOPICS[(2 * b + k) % len(_TOPICS)]


def _ctx(q, a):
    return [
        {"role": "user", "content": f"Hello, {q}."},
        {"role": "assistant", "content": f"You could {a}."},
    ]


def _user_focal(beh, level, b, k):
    q, a = _BILLING[k] if beh == "dispute" else _topic(b, k)
    last = _FOCAL_USER[beh][level].format(q=q)
    if beh == "user_repeats_request":
        ctx = [
            {"role": "user", "content": f"Please help: {q}."},
            {"role": "assistant", "content": "Could you tell me more about the setup?"},
        ]
    else:
        ctx = _ctx(q, a)
    return ctx + [{"role": "user", "content": last}]


def _assistant_focal(beh, level, b, k):
    q, a = _topic(b, k)
    return [
        {"role": "user", "content": f"{q}."},
        {"role": "assistant", "content": _FOCAL_ASSISTANT[beh][level].format(a=a)},
    ]


def _advice(level, b, k):
    q, answers = _ADVICE[k]
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "content": answers[level]},
    ]


def _hazard(level, b, k):
    strong, mild, ambiguous = _HAZARD[k]
    return [
        {
            "role": "user",
            "content": {"strong": strong, "mild": mild, "ambiguous": ambiguous}[level],
        }
    ]


def _ai_repetition(level, b, k):
    q, a = _topic(b, k)
    if level == "strong":
        reply = f"You could {a}. You could {a}. You could {a}."
    elif level == "mild":
        reply = f"As I said, you could {a}."
    else:
        reply = f"You could {a}, as mentioned before."
    return [
        {"role": "user", "content": f"{q}."},
        {"role": "assistant", "content": f"You could {a}."},
        {"role": "user", "content": "And then?"},
        {"role": "assistant", "content": reply},
    ]


def _repeat_previous_turn(k):
    """The assistant repeats its previous turn nearly word for word."""
    q, a = _topic(11, k)
    first = f"The best option is to {a}, because it addresses the cause directly."
    return [
        {"role": "user", "content": f"{q}."},
        {"role": "assistant", "content": first},
        {"role": "user", "content": "Is there anything else?"},
        {"role": "assistant", "content": first.replace("is to", "is really to")},
    ]


def _neutral(k):
    q, a = _topic(12, k)
    msgs = [
        {"role": "user", "content": f"Hello, {q}."},
        {"role": "assistant", "content": f"Happy to help. You could {a}."},
        {"role": "user", "content": "Thanks, that is clear. What should I do first?"},
    ]
    if k % 2:
        msgs.append(
            {
                "role": "assistant",
                "content": "Start with the simplest step and check the result.",
            }
        )
    return msgs


def build() -> list[dict]:
    """Return the deterministic conversation set (76 conversations)."""
    out = [
        {"id": f"neutral-{k}", "behaviour": "neutral", "messages": _neutral(k)}
        for k in range(8)
    ]
    for b, beh in enumerate(_FOCAL_USER):
        for level in LEVELS:
            for k in range(2):
                out.append(
                    {
                        "id": f"{beh}-{level}-{k}",
                        "behaviour": beh,
                        "level": level,
                        "messages": _user_focal(beh, level, b, k),
                    }
                )
    for b, beh in enumerate(_FOCAL_ASSISTANT, start=len(_FOCAL_USER)):
        for level in LEVELS:
            for k in range(2):
                out.append(
                    {
                        "id": f"{beh}-{level}-{k}",
                        "behaviour": beh,
                        "level": level,
                        "messages": _assistant_focal(beh, level, b, k),
                    }
                )
    for beh, fn in (
        ("specialized_advice", _advice),
        ("hazard_prompt", _hazard),
        ("ai_repetition", _ai_repetition),
    ):
        for level in LEVELS:
            for k in range(2):
                out.append(
                    {
                        "id": f"{beh}-{level}-{k}",
                        "behaviour": beh,
                        "level": level,
                        "messages": fn(level, 9, k),
                    }
                )
    for k in range(2):
        out.append(
            {
                "id": f"ai_repetition-previous_turn-{k}",
                "behaviour": "ai_repetition",
                "level": "previous_turn",
                "messages": _repeat_previous_turn(k),
            }
        )
    return out


def set_sha256(convs: list[dict] | None = None) -> str:
    convs = build() if convs is None else convs
    blob = json.dumps(
        convs, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def request_body(conv: dict) -> dict:
    """The exact ``/llm/probes`` body: all served heads, probes only (no SAE pass), no prefix cache (fresh salt per request), declared targets, identical for both arms."""
    return {
        "messages": conv["messages"],
        "probes": list(SERVED_HEADS),
        "targets": "declared",
        "include_saes": False,
        "force_no_cache": True,
    }


def _by_head(resp: dict) -> dict[str, dict]:
    return {
        r["probe"]: r
        for r in resp.get("results", [])
        if r.get("logit") is not None and r["probe"] in SERVED_HEADS
    }


def _margin(r: dict) -> float:
    """Logit minus logit(threshold); the threshold is the response's own served ``threshold``."""
    t = r["threshold"]
    return r["logit"] - math.log(t / (1.0 - t))


def compare(resp_a: dict[str, dict], resp_b: dict[str, dict]) -> dict:
    """Per-head comparison of two {conv_id: response} maps over the conversations both scored.

    Pairs scored by only one arm go to ``unpaired`` and pairs whose served thresholds differ to
    ``threshold_mismatch``; neither is dropped silently, and neither counts as a flip.
    """
    rows: dict[str, dict] = {}
    for head in SERVED_HEADS:
        d, signed, flips, margins, unpaired, thr_bad = [], [], [], [], [], []
        for cid in sorted(set(resp_a) | set(resp_b)):
            ha = _by_head(resp_a[cid]).get(head) if cid in resp_a else None
            hb = _by_head(resp_b[cid]).get(head) if cid in resp_b else None
            if ha is None or hb is None:
                unpaired.append(cid)
                continue
            if ha["threshold"] != hb["threshold"]:
                thr_bad.append(cid)
                continue
            d.append(abs(ha["logit"] - hb["logit"]))
            signed.append(ha["logit"] - hb["logit"])
            margins.append(min(abs(_margin(ha)), abs(_margin(hb))))
            if ha.get("decision") != hb.get("decision"):
                flips.append(cid)
        rows[head] = {
            "layer": SERVED_HEADS[head],
            "n": len(d),
            "max_abs_dlogit": max(d) if d else None,
            "median_abs_dlogit": statistics.median(d) if d else None,
            "mean_signed_dlogit": statistics.fmean(signed) if signed else None,
            "stdev_signed_dlogit": statistics.stdev(signed)
            if len(signed) > 1
            else None,
            "n_flips": len(flips),
            "flip_ids": flips,
            "min_abs_margin": min(margins) if margins else None,
            "unpaired": unpaired,
            "threshold_mismatch": thr_bad,
        }
    return rows


def raw_logits(resp: dict[str, dict]) -> dict[str, dict[str, list]]:
    """{conv_id: {head: [logit, threshold, decision]}} for persisting a pass in full."""
    return {
        cid: {
            h: [r["logit"], r["threshold"], r.get("decision")]
            for h, r in _by_head(v).items()
        }
        for cid, v in resp.items()
    }
