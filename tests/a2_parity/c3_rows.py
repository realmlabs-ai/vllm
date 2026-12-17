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


def stale_rows(
    alone: list[dict[int, np.ndarray]], conc: list[dict[int, np.ndarray]]
) -> list:
    """(prompt, token) of concurrent rows that match another prompt's alone row better than their own.

    An inverted index over every alone row keeps this near-linear: for one concurrent row the
    intersection with all alone rows is a ``bincount`` over the posting lists of its features.
    """
    flat, owner = [], []
    for i, rows in enumerate(alone):
        for t in sorted(rows):
            flat.append(rows[t])
            owner.append(i)
    owner_a = np.asarray(owner)
    sizes = np.asarray([len(r) for r in flat])
    post: dict[int, list[int]] = defaultdict(list)
    for r, feats in enumerate(flat):
        for f in feats.tolist():
            post[f].append(r)
    post_a = {f: np.asarray(v) for f, v in post.items()}
    bad = []
    for i, rows in enumerate(conc):
        own = alone[i]
        for t, feats in rows.items():
            hits = [post_a[f] for f in feats.tolist() if f in post_a]
            if not hits:
                continue
            inter = np.bincount(np.concatenate(hits), minlength=len(flat))
            jac = inter / (len(feats) + sizes - inter)
            best_other = float(jac[owner_a != i].max()) if (owner_a != i).any() else 0.0
            own_j = jaccard(feats, own[t]) if t in own else 0.0
            if best_other > own_j:
                bad.append((i, t, round(own_j, 3), round(best_other, 3)))
    return bad
