# ruff: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the managed-MLS C3 and HL1 results of two arms (stdlib; run with ``python -P``).

``c3_compare.py <fixed_stage_dir> <fork_stage_dir>`` reads each stage's ``a2_run.json``
(``C3_MANAGED``) and ``managed_hl1_<arm>.json`` and checks, as agreed with the capture owner:

* asserted stale rows are 0 on both arms;
* the fixed tree's strict and prefix-only stale counts are no worse than the fork's;
* per-prompt mean agreement (concurrent vs alone) of the fixed tree is within 0.02 of the fork's;
* HL1 through ``probe_check.compare`` (0 flips, |signed mean| <= 0.03, max |delta| <= 0.30).

Rows with a best other-prompt Jaccard >= 0.9 are listed for a hand look. Exit 1 on any failure.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    import probe_check
except ImportError:  # imported as a package module (tests)
    from tests.a2_parity import probe_check

JACCARD_TOL = 0.02


def load(stage_dir: str, arm: str) -> dict:
    return json.loads((Path(stage_dir) / "a2_run.json").read_text())["cases"][
        "C3_MANAGED"
    ][arm]


def compare(fixed: dict, fork: dict) -> list[str]:
    """Failures (empty = pass) from two ``C3_MANAGED`` arm records; prints the evidence."""
    bad = []
    cf, ck = fixed["c3"], fork["c3"]
    for name, c in (("fixed", cf), ("fork", ck)):
        if c["n_stale"]["asserted"]:
            bad.append(f"{name}: {c['n_stale']['asserted']} asserted stale rows")
    for kind in ("strict", "prefix"):
        print(f"stale ({kind}): fixed={cf['n_stale'][kind]} fork={ck['n_stale'][kind]}")
        if cf["n_stale"][kind] > ck["n_stale"][kind]:
            bad.append(f"fixed has more {kind} stale rows than the fork")
    for name, c in (("fixed", cf), ("fork", ck)):
        print(f"{name} near-exact rows to inspect: {c['stale']['near_exact']}")
    for i, (a, b) in enumerate(zip(cf["agreement"], ck["agreement"])):
        print(f"prompt {i}: agreement fixed={a:.4f} fork={b:.4f} diff={a - b:+.4f}")
        if abs(a - b) > JACCARD_TOL:
            bad.append(
                f"prompt {i}: agreement differs by {a - b:+.4f} (> {JACCARD_TOL})"
            )
    return bad


def main(fixed_dir: str, fork_dir: str) -> int:
    bad = compare(load(fixed_dir, "fixed"), load(fork_dir, "fork"))
    rc = probe_check.compare(
        str(Path(fixed_dir) / "managed_hl1_fixed.json"),
        str(Path(fork_dir) / "managed_hl1_fork.json"),
    )
    if rc:
        bad.append("HL1 compare failed")
    print("FAIL: " + "; ".join(bad) if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
