# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read resolved engine settings from a server's startup log.

The patterns are the best reading of vLLM's startup config echo and have not been run
against a GPU log yet; each helper raises with the log path when it finds nothing, so a
wrong pattern fails loudly instead of passing on an empty comparison.
"""

from __future__ import annotations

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


def capture_sizes(log: Path) -> list[int]:
    m = re.findall(r"cudagraph_capture_sizes['\"=:\s]+\[([0-9,\s]+)\]", _read(log))
    if not m:
        raise AssertionError(f"no cudagraph_capture_sizes in {log}")
    return sorted(int(x) for x in m[-1].replace(" ", "").split(",") if x)


def block_size(log: Path) -> int:
    """Largest block_size the engine reports (hybrid models align to a larger block)."""
    m = re.findall(r"block_size['\"=:\s]+(\d+)", _read(log))
    if not m:
        raise AssertionError(f"no block_size in {log}")
    return max(int(x) for x in m)
