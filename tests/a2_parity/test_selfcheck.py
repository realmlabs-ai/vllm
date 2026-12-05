# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks that the A2 suite is internally consistent (no GPU, no weights)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from tests.a2_parity import distance, env, matrix

HERE = Path(__file__).parent


def test_every_matrix_case_is_recorded_by_some_test():
    src = "".join(
        p.read_text() for p in HERE.glob("test_*.py") if p.name != "test_selfcheck.py"
    )
    recorded = set(re.findall(r'recorder\.add\(\s*"([A-Za-z0-9_.]+)"', src))
    missing = matrix.VLLM_ROWS - recorded
    assert not missing, f"matrix cases with no test: {sorted(missing)}"


def test_every_recorded_case_is_a_vllm_row():
    src = "".join(
        p.read_text() for p in HERE.glob("test_*.py") if p.name != "test_selfcheck.py"
    )
    assert (
        set(re.findall(r'recorder\.add\(\s*"([A-Za-z0-9_.]+)"', src))
        <= matrix.VLLM_ROWS
    )


def test_fingerprint_and_artifact_roundtrip(tmp_path):
    fp = env.fingerprint()
    assert len(fp["git_head"]) == 40 and fp["freeze_count"] > 0
    digest = env.write_artifact(tmp_path, "x.json", {"fp": fp})
    assert digest == env.sha256_file(tmp_path / "x.json")


def test_model_identity_hashes_every_weight_and_config_file(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model-00001.safetensors").write_bytes(b"abc")
    (tmp_path / "notes.txt").write_text("ignored")
    ident = env.model_identity(tmp_path)
    assert set(ident["files"]) == {"config.json", "model-00001.safetensors"}


def test_distance_measures():
    x = np.random.default_rng(0).standard_normal((50, 16)).astype(np.float32)
    assert distance.rel_fro(x, x) == 0.0 and distance.cos_p1(x, x) > 0.9999
    assert abs(distance.rel_fro(x * 1.01, x) - 0.01) < 1e-6
    bf = (x.view(np.uint32) >> 16).astype(
        np.uint16
    )  # truncated bf16 as the reader returns it
    assert np.allclose(distance.to_float32(bf, "bfloat16"), x, rtol=1e-2)
