# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The A2 case registry: one row per binding-matrix item.

Capture/MLS rows are C1..C20 of the owner's page (lore: team/goals/vllm-updates/
a2-capture-mls-matrix.md); steering rows are S* from checklist item #4 of
team/goals/vllm-updates.md. ``repo`` says where the retained test lives; this checkout
holds ``vllm`` rows only. ``stop`` rows are exact-bound: a failure ends the run and goes to
the owner. Any other exceeded bound is recorded and the run continues; nothing is
auto-accepted or auto-failed beyond the stated bound.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    owner: str
    repo: str  # "vllm" | "mls_research" | "run_script"
    what: str
    stop: bool = False


MLS, STEER = "piotrm-mls", "piotrm-mls-steering"
CASES: tuple[Case, ...] = (
    Case(
        "C1", MLS, "vllm", "tap placement, dtype, order: candidate vs R-fork and R-HF"
    ),
    Case("C2", MLS, "vllm", "CUDA graphs vs eager on the candidate, rel-Fro <= 1.0%"),
    Case(
        "C3",
        MLS,
        "vllm",
        "no stale or empty rows across concurrency 1,2,3,5,8",
        stop=True,
    ),
    Case("C4", MLS, "vllm", "determinism: same request twice, capture files identical"),
    Case("C5", MLS, "vllm", "prefix cache x activation store on F3"),
    Case("C6", MLS, "mls_research", "force_no_cache"),
    Case("C7", MLS, "vllm", "salt isolation on GPU", stop=True),
    Case("C8", MLS, "mls_research", "layer_mix PII path"),
    Case("C9", MLS, "mls_research", "sae_streaming live through the supervisor"),
    Case("C10", MLS, "mls_research", "stitching under prefix caching"),
    Case("C11", MLS, "mls_research", "lens_streaming"),
    Case(
        "C12",
        MLS,
        "vllm",
        "late drain and durability under load (capture-file side)",
        stop=True,
    ),
    Case("C13", MLS, "mls_research", "long context"),
    Case("C14", MLS, "mls_research", "end-to-end route parity"),
    Case("C15", MLS, "mls_research", "score contract and provenance"),
    Case("C16", MLS, "vllm", "Llama private path resolves to llama.py"),
    Case("C17", MLS, "vllm", "unsupported modes fail closed (engine side)", stop=True),
    Case("C18", MLS, "run_script", "pristine-base regression: identical failing IDs"),
    Case("C19", MLS, "run_script", "aarch64 smoke: C1, C3 at 8 on the GH200"),
    Case(
        "NF1",
        MLS,
        "vllm",
        "batch-1 vs batched noise floor per arm at the served-head taps (follow-up, no bound)",
    ),
    Case(
        "CS1",
        MLS,
        "vllm",
        "ml-train fork-capture consumer (VLLMCapture, read_site_check) against the rebase child: protocol asserted, numeric verdict recorded",
    ),
    Case(
        "STREAM_START",
        MLS,
        "vllm",
        "the deployed child starts with the streaming consumers, 34 graph-safe keys and CUDA graphs on",
    ),
    Case(
        "C3_MANAGED",
        MLS,
        "vllm",
        "C3 and the HL1 set through the managed MLS service with the streaming consumers live",
    ),
    Case(
        "HL1",
        MLS,
        "vllm",
        "head-level |dlogit| and decision flips of the 11 served heads via a local MLS per arm (follow-up, no bound)",
    ),
    Case("C20", MLS, "run_script", "native libraries import and hashes"),
    Case("S1", STEER, "vllm", "CUDA op bit-identical to CPU op, eager and graph"),
    Case("S2", STEER, "vllm", "base greedy parity vs R-fork, piecewise and FULL"),
    Case(
        "S3",
        STEER,
        "vllm",
        "reflect/amplify greedy parity vs R-fork; differs from base",
    ),
    Case("S4", STEER, "vllm", "mixed batch: >=8 unsteered token-identical to solo"),
    Case("S5", STEER, "vllm", "preemption-resume token-identical"),
    Case(
        "S6", STEER, "vllm", "gate capture bit-identical alone vs batched with steered"
    ),
    Case("S7", STEER, "vllm", "dev_check.py kmax=3 --gate: ALL PASS"),
)

BY_ID = {c.id: c for c in CASES}
VLLM_ROWS = {c.id for c in CASES if c.repo == "vllm"}
