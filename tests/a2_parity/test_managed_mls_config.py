# ruff: noqa: E501
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-free config check for the managed-MLS test: MLS accepts the environment and builds the child command.

Not marked ``a2_gpu`` so it runs with CUDA hidden; it skips unless ``A2_MLS_MANAGED_BIN`` is set.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.a2_parity.test_managed_mls_gpu import managed_env
from tests.a2_parity.test_streaming_start_gpu import _arm_python_and_path

_CONFIG_SCRIPT = """
import json, os, sys
from realm.ml.llm.routes import build_router
from realm.ml.vllm.supervisor import VLLMChild, _child_configs_from_env
build_router()
(cfg,) = _child_configs_from_env()
print(json.dumps(VLLMChild(cfg)._args()))
sys.stdout.flush()
os._exit(0)  # the router starts threads that abort the interpreter at normal exit
"""


def test_managed_mls_env_builds_the_router(
    request, qwen_snapshot, ranking_path, art_dir
):
    """Config check without a GPU: MLS accepts this environment (a refused one costs a window).

    Run with CUDA hidden; ``build_router`` reads the steering gate/ranking and the signal settings.
    """
    mls_bin = os.environ.get("A2_MLS_MANAGED_BIN")
    if not (mls_bin and os.environ.get("A2_MLS_PROBES_REV")):
        pytest.skip("A2_MLS_MANAGED_BIN / A2_MLS_PROBES_REV not set")
    python, front = _arm_python_and_path("fork", request)
    env, _ = managed_env(
        python, front, art_dir, "cfgcheck", qwen_snapshot, ranking_path
    )
    env["CUDA_VISIBLE_DEVICES"] = ""
    # the managed service learns its child URL only after the child starts; any URL builds the router
    env["VLLM_HS_URL"] = "http://127.0.0.1:9"
    mls_python = str(Path(mls_bin).with_name("python"))
    out = subprocess.run(
        [
            mls_python,
            "-c",
            _CONFIG_SCRIPT,
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-1500:]
    argv = json.loads(out.stdout.strip().splitlines()[-1])
    (art_dir / "managed_child_argv.json").write_text(json.dumps(argv, indent=1))
    assert any(a.startswith("sae_streaming:") for a in argv), argv
    assert any(a.startswith("lens_streaming:") for a in argv), argv
    assert argv.count("--capture-graphsafe-key") == 34, argv.count(
        "--capture-graphsafe-key"
    )
