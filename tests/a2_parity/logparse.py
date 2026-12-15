# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read resolved engine settings from a server's startup log.

The patterns are the best reading of vLLM's startup config echo and have not been run
against a GPU log yet; each helper raises with the log path when it finds nothing, so a
wrong pattern fails loudly instead of passing on an empty comparison.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def _read(log: Path) -> str:
    return Path(log).read_text(errors="replace")


def resolved_graph_mode(log: Path) -> str:
    m = re.findall(
        r"cudagraph_mode['\"=:\s<]+(?:CUDAGraphMode\.)?([A-Z_]+)", _read(log)
    )
    if not m:
        raise AssertionError(f"no cudagraph_mode in {log}")
    return m[-1]


def engine_commit(log: Path) -> str:
    """Commit the engine was built from, from the ``+g<sha>`` of its boot line."""
    m = re.findall(r"Initializing a V1 LLM engine \(v[^)]*\+g([0-9a-f]+)", _read(log))
    if not m:
        raise AssertionError(f"no engine version line in {log}")
    return m[-1]


def assert_build(log: Path, commit: str) -> None:
    got = engine_commit(log)
    assert got.startswith(commit[: len(got)]) or commit.startswith(got), (
        f"{Path(log).name}: engine built from {got}, expected {commit}"
    )


def capture_sizes(log: Path) -> list[int]:
    m = re.findall(r"cudagraph_capture_sizes['\"=:\s]+\[([0-9,\s]+)\]", _read(log))
    if not m:
        raise AssertionError(f"no cudagraph_capture_sizes in {log}")
    return sorted(int(x) for x in m[-1].replace(" ", "").split(",") if x)


def block_size(log: Path) -> int:
    """Prefix-cache granularity in tokens.

    Hybrid models (Qwen3.5) align the attention block to the mamba page: the engine
    logs ``Setting attention block size to N tokens ...``; that line wins. Without it
    (Llama) the largest ``block_size`` of the config echo is used.
    """
    text = _read(log)
    hybrid = re.findall(r"Setting attention block size to (\d+) tokens", text)
    if hybrid:
        return int(hybrid[-1])
    m = re.findall(r"block_size['\"=:\s]+(\d+)", text)
    if not m:
        raise AssertionError(f"no block size in {log}")
    return max(int(x) for x in m)


def graph_summary(log: Path) -> str | None:
    """The fork's ``Profiling CUDA graph memory: PIECEWISE=19 ...`` summary line."""
    m = re.findall(r"Profiling CUDA graph memory: ([^\n]+)", _read(log))
    return m[-1].strip() if m else None


def schedule_segments(path) -> dict[str, list]:
    """The schedule log split at the ``{"marker": name}`` lines the test writes: {name: [step, ...]}."""
    out: dict[str, list] = {}
    cur = None
    for line in Path(path).read_text().splitlines():
        d = json.loads(line)
        if "marker" in d:
            cur = out.setdefault(d["marker"], [])
        elif cur is not None:
            cur.append(d["step"])
    return out


def first_step_difference(a: list, b: list) -> int | None:
    """First step whose composition differs (a length difference counts at the shorter length)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
