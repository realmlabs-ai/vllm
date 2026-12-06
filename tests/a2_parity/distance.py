# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distance measures from the capture matrix (rel-Fro, per-token cosine)."""

from __future__ import annotations

import numpy as np


def to_float32(arr: np.ndarray, dtype: str) -> np.ndarray:
    """Decode a reader array (bf16 comes back as raw uint16) to float32."""
    if dtype == "bfloat16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def rel_fro(cand: np.ndarray, ref: np.ndarray) -> float:
    """||cand - ref|| / ||ref|| over all positions."""
    assert cand.shape == ref.shape, (cand.shape, ref.shape)
    return float(np.linalg.norm(cand - ref) / np.linalg.norm(ref))


def cos_p1(cand: np.ndarray, ref: np.ndarray) -> float:
    """First percentile of the per-token cosine."""
    den = np.linalg.norm(cand, axis=-1) * np.linalg.norm(ref, axis=-1)
    keep = den > 0  # all-zero rows are counted by the zero-row checks, not here
    return float(np.percentile(((cand * ref).sum(-1))[keep] / den[keep], 1))
