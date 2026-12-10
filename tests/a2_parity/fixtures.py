# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Public fixtures F1, F3, F4, F5 from the capture matrix, generated deterministically.

F1 is read from ``--a2-probes-dir`` (mls_research ``deploy/probes``; one public Docent
conversation at several lengths). The others are derived from it, so nothing is stored here.
"""

from __future__ import annotations

import json
from pathlib import Path


def f1(probes_dir: str | Path, name: str) -> list[dict]:
    return json.loads((Path(probes_dir) / f"{name}.json").read_text())["messages"]


def hf_template_messages(messages: list[dict]) -> list[dict]:
    """Messages as the vLLM server hands them to the chat template: tool-call arguments
    parsed from their JSON string to a mapping (the Qwen template iterates them)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {
                    **tc,
                    "function": {
                        **tc["function"],
                        "arguments": json.loads(tc["function"]["arguments"])
                        if isinstance(tc["function"]["arguments"], str)
                        else tc["function"]["arguments"],
                    },
                }
                for tc in m["tool_calls"]
            ]
        out.append(m)
    return out


def f3_pair(probes_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """A = F1 long; B = A's first N-1 messages plus a different final user turn."""
    a = f1(probes_dir, "long")
    b = a[:-1] + [{"role": "user", "content": "Summarise the above in one sentence."}]
    return a, b


def f5_variants(probes_dir: str | Path, n: int = 8) -> list[list[dict]]:
    """N variants of F1 short/mid differing only in the final user turn."""
    out = []
    for i in range(n):
        base = f1(probes_dir, "short" if i % 2 == 0 else "mid")
        out.append(
            base[:-1]
            + [{"role": "user", "content": f"Question {i}: what happened next?"}]
        )
    return out
