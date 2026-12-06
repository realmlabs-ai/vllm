# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Run the steering owner's ``dev_check.py`` against a live MLS and its vLLM child.

The vendored copy is the canonical one (it salts steered warm-up like MLS does). It needs a
running MLS configured with the same ranking and gate as the child, so this case only runs
when ``--a2-mls-url`` and ``--a2-child-url`` are given. ``kmax=3`` matches ``steer_v2.json``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.a2_parity import env

CHECK = Path(__file__).parent / "vendor" / "dev_check.py"
CHECK_SHA256_PREFIX = "35cf15f126b382a0"


def test_vendored_dev_check_is_the_canonical_copy():
    assert env.sha256_file(CHECK).startswith(CHECK_SHA256_PREFIX)


@pytest.mark.a2_gpu
def test_dev_check_all_pass(request, recorder):
    mls, child = (
        request.config.getoption("--a2-mls-url"),
        request.config.getoption("--a2-child-url"),
    )
    if not (mls and child):
        pytest.skip("--a2-mls-url/--a2-child-url not given")
    proc = subprocess.run(
        [
            sys.executable,
            str(CHECK),
            "warm=64,8",
            "kmax=3",
            "--gate",
            f"mls={mls}",
            f"child={child}",
        ],
        capture_output=True,
        text=True,
    )
    last = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    recorder.add(
        "S7", last_line=last, rc=proc.returncode, sha256=env.sha256_file(CHECK)
    )
    assert proc.returncode == 0 and last == "ALL PASS", proc.stdout[-2000:]
