# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Batch-1 vs batched noise floor of each arm, beside the candidate-vs-R-fork delta (NF1).

Follow-up requested by piotrm-mls (2026-12-14): the C1 candidate-vs-fork difference has no
reference for "how much does this build differ from itself under a different batch". Each
arm is served eager on the production flags, same host and build, and the same F1 prompt is
captured at the served-head taps (pre_attn at 17, 21 and 24, which is what the layer-16, 20
and 23 heads read) in four conditions:

- ``alone`` and ``alone_repeat``: two separate single requests (repeat-to-repeat jitter);
- ``prefill_batch``: submitted together with seven unsteered neighbours;
- ``amid_decode``: submitted while seven neighbours are decoding.

Every capture carries a fresh cache salt, so no prefill is served from blocks an earlier
capture left behind. Default mode (not batch-invariant). The test records numbers and the
scheduler's observed concurrency and sets no tolerance: acceptance is the owner's decision.
"""

from __future__ import annotations

import contextlib
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tests.a2_parity import captures as cap
from tests.a2_parity import client, distance, fixtures, logparse
from tests.a2_parity.conftest import CANDIDATE_COMMIT, REFERENCE_COMMIT
from tests.a2_parity.server import serve
from tests.a2_parity.test_capture_gpu import _args, metric

pytestmark = pytest.mark.a2_gpu

LAYERS = (17, 21, 24)  # the heads at 16, 20 and 23 read pre_attn@(L+1)
HOOKS = {"pre_attn": list(LAYERS)}
NEIGHBOURS = 7
CONDITIONS = ("alone_repeat", "prefill_batch", "amid_decode")


def _capture(base, root, tag, messages) -> cap.Rows:
    return cap.capture(
        base,
        root,
        tag,
        messages,
        hooks=HOOKS,
        salt=f"a2-nf-{tag}-{uuid.uuid4().hex}",
    )


class _Running:
    """Max of vllm:num_requests_running while a batched capture is in flight."""

    def __init__(self, base: str):
        self.base, self.max, self._stop = base, 0.0, threading.Event()
        self._t = threading.Thread(target=self._poll, daemon=True)

    def _poll(self):
        while not self._stop.is_set():
            with contextlib.suppress(Exception):  # a missed sample only lowers the max
                self.max = max(self.max, metric(self.base, "vllm:num_requests_running"))
            time.sleep(0.05)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


def _batched(base, root, tag, messages, decoding: bool) -> tuple[cap.Rows, float]:
    """Capture ``messages`` while seven unsteered neighbours prefill or decode."""
    with _Running(base) as seen, ThreadPoolExecutor(NEIGHBOURS + 1) as ex:
        others = [
            ex.submit(
                client.chat_tokens,
                base,
                client.PROMPTS[i % len(client.PROMPTS)],
                None,
                256 if decoding else 1,
                f"a2-nf-nb-{tag}-{i}-{uuid.uuid4().hex}",
            )
            for i in range(NEIGHBOURS)
        ]
        if decoding:
            time.sleep(1.0)  # let the neighbours reach decode before the target arrives
        row = ex.submit(_capture, base, root, tag, messages)
        for f in others:
            f.result()
        rows = row.result()
    return rows, seen.max


@pytest.fixture(scope="module")
def root(art_dir) -> Path:
    return Path(tempfile.mkdtemp(prefix="a2-cap-nf-", dir=art_dir))


@pytest.fixture(scope="module")
def noise_arms(
    server_env, candidate_python, reference_python, qwen_snapshot, root, art_dir,
    probes_dir, graphsafe_flags,
):  # fmt: skip
    out = {}
    for arm, py in (("cand", candidate_python), ("fork", reference_python)):
        log = art_dir / f"nf_{arm}.log"
        with serve(
            py,
            _args(qwen_snapshot, root, "eager", extra=graphsafe_flags),
            log,
            server_env,
        ) as base:
            logparse.assert_build(
                log, CANDIDATE_COMMIT if arm == "cand" else REFERENCE_COMMIT
            )
            res = {}
            for name in ("short", "long"):
                msgs = fixtures.f1(probes_dir, name)
                row = {"alone": _capture(base, root, f"nf-{arm}-{name}-a1", msgs)}
                row["alone_repeat"] = _capture(base, root, f"nf-{arm}-{name}-a2", msgs)
                running = {}
                for cond, decoding in (("prefill_batch", False), ("amid_decode", True)):
                    row[cond], running[cond] = _batched(
                        base, root, f"nf-{arm}-{name}-{cond}", msgs, decoding
                    )
                row["max_running"] = running
                res[name] = row
            out[arm] = res
    return out


def test_nf1_batch_noise_floor_per_arm(noise_arms, recorder):
    floor, delta, seen = {}, {}, {}
    for arm, res in noise_arms.items():
        for name, row in res.items():
            seen[f"{arm}/{name}"] = row["max_running"]
            base_rows = row["alone"]
            for layer in LAYERS:
                key = (layer, "pre_attn")
                ref = base_rows.arrays[key]
                assert distance.zero_rows(ref) == 0, f"{arm}/{name}/{key}: zero rows"
                for cond in CONDITIONS:
                    got = row[cond].arrays[key]
                    assert got.shape == ref.shape, f"{arm}/{name}/{key}/{cond}"
                    floor[f"{arm}/{name}/{layer}_pre_attn/{cond}"] = {
                        "rel_fro": distance.rel_fro(got, ref),
                        "bit_equal": bool(np.array_equal(got, ref)),
                    }
    for name in ("short", "long"):
        for layer in LAYERS:
            key = (layer, "pre_attn")
            delta[f"{name}/{layer}_pre_attn"] = distance.rel_fro(
                noise_arms["cand"][name]["alone"].arrays[key],
                noise_arms["fork"][name]["alone"].arrays[key],
            )
    recorder.add(
        "NF1",
        floor=floor,
        cand_vs_fork_alone=delta,
        max_requests_running=seen,
        neighbours=NEIGHBOURS,
        mode="eager, prefix cache on with a fresh salt per capture, not batch-invariant",
    )
