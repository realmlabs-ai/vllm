# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference reader for filesystem-captured activations.

Reads the on-disk format produced by :class:`FilesystemConsumer` and
returns the captured tensors as NumPy arrays. NumPy-only (no torch) so
offline analysis scripts can import it in a lightweight environment.

Layout (one file per ``(layer, hook)``)::

    {root}/{tag}/{request}/{layer}_{hook}.bin    raw bytes, residual dtype
    {root}/{tag}/{request}/{layer}_{hook}.json   {request_id, layer, hook,
                                                  shape, dtype, ...}

The ``.bin`` files hold
raw little-endian bytes in the model's residual dtype, with ``bfloat16``
stored as raw ``uint16`` (NumPy has no native bf16). Such captures are
returned here as ``uint16`` arrays; recover bf16 with
``torch.from_numpy(arr).view(torch.bfloat16)``.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass

import numpy as np

# Logical dtype string (as recorded in the sidecar) -> NumPy dtype used to
# interpret the on-disk bytes. bfloat16 has no NumPy equivalent, so its
# bytes are read as uint16 (their on-disk representation).
_DTYPE_TO_NUMPY: dict[str, str] = {
    "float64": "float64",
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "uint16",
    "uint16": "uint16",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
}

# Used when a per_file sidecar predates the self-describing ``dtype`` field.
_DEFAULT_DTYPE = "float32"


@dataclass
class CaptureEntry:
    """One captured ``(layer, hook)`` tensor, decoded to NumPy."""

    layer: int
    hook: str
    array: np.ndarray  # shape (rows, hidden); bf16 captures come back uint16
    dtype: str  # logical dtype string from the sidecar (e.g. "bfloat16")


def _np_dtype(logical: str) -> np.dtype:
    try:
        return np.dtype(_DTYPE_TO_NUMPY[logical])
    except KeyError as exc:
        raise ValueError(
            f"unknown capture dtype {logical!r}; known: {sorted(_DTYPE_TO_NUMPY)}"
        ) from exc


def _decode(buf: bytes, shape: list[int], logical_dtype: str) -> np.ndarray:
    arr = np.frombuffer(buf, dtype=_np_dtype(logical_dtype))
    return arr.reshape(shape)


def read_per_file(bin_path: str | pathlib.Path) -> CaptureEntry:
    """Read a single ``per_file`` capture (``{layer}_{hook}.bin`` + sidecar)."""
    bin_path = pathlib.Path(bin_path)
    sidecar_path = bin_path.with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text())
    dtype = sidecar.get("dtype", _DEFAULT_DTYPE)
    shape = sidecar["shape"]
    array = _decode(bin_path.read_bytes(), shape, dtype)
    return CaptureEntry(
        layer=int(sidecar["layer"]),
        hook=str(sidecar["hook"]),
        array=array,
        dtype=dtype,
    )


def read_request(
    request_dir: str | pathlib.Path,
) -> dict[tuple[int, str], CaptureEntry]:
    """Read every capture for a request (one entry per ``{layer}_{hook}.bin``)."""
    out: dict[tuple[int, str], CaptureEntry] = {}
    for bin_path in sorted(pathlib.Path(request_dir).glob("*.bin")):
        entry = read_per_file(bin_path)
        out[(entry.layer, entry.hook)] = entry
    return out


__all__ = [
    "CaptureEntry",
    "read_per_file",
    "read_request",
]
