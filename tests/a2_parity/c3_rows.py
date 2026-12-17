# ruff: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure functions for the managed-MLS C3 check: SAE rows from ``/llm/saes``, agreement, stale rows.

A *row* is the set of feature ids one token activates. ``stale`` rows are detected by asking, for
each concurrent row, whether another prompt's alone rows match it better than its own alone row.
"""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np

WORDS = [
    "river",
    "lantern",
    "copper",
    "orbit",
    "meadow",
    "signal",
    "harbor",
    "velvet",
    "quartz",
    "ember",
    "falcon",
    "marble",
    "thunder",
    "willow",
    "cipher",
    "anchor",
    "prism",
    "juniper",
    "cobalt",
    "drift",
    "ledger",
    "mosaic",
    "nectar",
    "quiver",
    "saddle",
    "timber",
    "umber",
    "vortex",
    "wander",
    "yonder",
    "zephyr",
    "basalt",
    "canyon",
    "delta",
    "fjord",
    "glacier",
]


def make_prompt(seed: int, n_words: int) -> str:
    """Deterministic prose-like text whose prompts differ from each other at every position."""
    rng = random.Random(seed)
    sentences, left = [], n_words
    while left > 0:
        k = min(left, rng.randint(6, 14))
        sentences.append(
            " ".join(rng.choice(WORDS) for _ in range(k)).capitalize() + "."
        )
        left -= k
    return " ".join(sentences)


def rows_of(resp: dict) -> tuple[int, dict[int, np.ndarray]]:
    """(token count, {token index: sorted feature ids}) of a single-prompt ``/llm/saes`` response."""
    n = len(resp["tokens"])
    by_tok: dict[int, list[int]] = defaultdict(list)
    for tok, feat in resp["sparse_activations_indices"]:
        by_tok[tok].append(feat)
    return n, {t: np.unique(np.asarray(f, dtype=np.int64)) for t, f in by_tok.items()}


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = len(np.intersect1d(a, b, assume_unique=True))
    union = len(a) + len(b) - inter
    return inter / union if union else 1.0


def structure_problems(n_tokens: int, rows: dict[int, np.ndarray]) -> dict:
    """Row count must equal the token count and no row may be empty."""
    return {
        "n_tokens": n_tokens,
        "missing_rows": [t for t in range(n_tokens) if t not in rows],
        "empty_rows": [t for t, r in rows.items() if len(r) == 0],
    }


def agreement(alone: dict[int, np.ndarray], conc: dict[int, np.ndarray]) -> float:
    """Mean per-token Jaccard of the concurrent rows against the alone rows of the same prompt."""
    common = sorted(set(alone) & set(conc))
    return (
        float(np.mean([jaccard(alone[t], conc[t]) for t in common])) if common else 0.0
    )


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def stale_rows(
    alone: list[dict[int, np.ndarray]],
    conc: list[dict[int, np.ndarray]],
    tokens: list[list[int]],
    margin: float = 0.05,
) -> dict:
    """Concurrent rows that match another prompt's alone row better than their own alone row.

    Three views of the same comparison (owner-approved criterion, 2026-12-17):

    * ``strict``: any other prompt's row beats the own row, no exclusion, no margin;
    * ``prefix``: as strict, but a candidate row of another prompt at the *same position* is skipped
      when the two prompts share their token ids up to and including that position (the rows are
      meant to be equal there: chat-template header and the like);
    * ``asserted``: ``prefix`` flagged only when the other row beats the own row by more than ``margin``.

    ``near_exact`` lists rows whose best admissible other row has Jaccard >= 0.9, whatever the margin.
    Entries are ``(prompt, token, own, best_other)``. An inverted index over every alone row keeps the
    search near-linear: the intersection with all alone rows is a ``bincount`` over posting lists.
    """
    flat, owner = [], []
    index: dict[tuple[int, int], int] = {}
    for i, rows in enumerate(alone):
        for t in sorted(rows):
            index[(i, t)] = len(flat)
            flat.append(rows[t])
            owner.append(i)
    owner_a = np.asarray(owner)
    sizes = np.asarray([len(r) for r in flat])
    post: dict[int, list[int]] = defaultdict(list)
    for r, feats in enumerate(flat):
        for f in feats.tolist():
            post[f].append(r)
    post_a = {f: np.asarray(v) for f, v in post.items()}
    prefix = {
        (i, j): common_prefix(tokens[i], tokens[j])
        for i in range(len(alone))
        for j in range(len(alone))
        if i != j
    }
    out: dict[str, list] = {
        "strict": [],
        "prefix": [],
        "asserted": [],
        "near_exact": [],
    }
    for i, rows in enumerate(conc):
        own = alone[i]
        for t, feats in rows.items():
            hits = [post_a[f] for f in feats.tolist() if f in post_a]
            if not hits:
                continue
            inter = np.bincount(np.concatenate(hits), minlength=len(flat))
            jac = inter / (len(feats) + sizes - inter)
            other = owner_a != i
            own_j = jaccard(feats, own[t]) if t in own else 0.0
            best = float(jac[other].max()) if other.any() else 0.0
            admissible = other.copy()
            for j in range(len(alone)):
                if j != i and t < prefix[(i, j)] and (j, t) in index:
                    admissible[index[(j, t)]] = False
            best_adm = float(jac[admissible].max()) if admissible.any() else 0.0
            entry = (i, t, round(own_j, 3), round(best_adm, 3))
            if best > own_j:
                out["strict"].append((i, t, round(own_j, 3), round(best, 3)))
            if best_adm > own_j:
                out["prefix"].append(entry)
            if best_adm - own_j > margin:
                out["asserted"].append(entry)
            if best_adm >= 0.9:
                out["near_exact"].append(entry)
    return out
