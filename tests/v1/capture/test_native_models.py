# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Llama is routed back to the native modelling code that carries capture taps."""

import tomllib
from pathlib import Path

import pytest

from vllm import ModelRegistry
from vllm.v1.capture import native_models

LLAMA_ARCHS = ("LlamaForCausalLM", "LLaMAForCausalLM")


@pytest.fixture
def restore_registry():
    saved = dict(ModelRegistry.models)
    yield
    ModelRegistry.models.clear()
    ModelRegistry.models.update(saved)


def _target(arch: str) -> tuple[str, str]:
    entry = ModelRegistry.models[arch]
    return entry.module_name, entry.class_name


def test_upstream_routes_llama_to_transformers_backend(restore_registry):
    # Documents why the plugin exists: if this stops holding, drop the plugin.
    assert _target("LlamaForCausalLM") == (
        "vllm.model_executor.models.transformers",
        "TransformersForCausalLM",
    )


@pytest.mark.parametrize("arch", LLAMA_ARCHS)
def test_register_points_llama_at_native_implementation(
    arch, restore_registry, monkeypatch
):
    monkeypatch.delenv("VLLM_CAPTURE_NATIVE_LLAMA", raising=False)
    native_models.register()
    assert _target(arch) == ("vllm.model_executor.models.llama", "LlamaForCausalLM")


@pytest.mark.parametrize("value", ["0", "false", "False"])
def test_register_can_be_disabled(value, restore_registry, monkeypatch):
    before = _target("LlamaForCausalLM")
    monkeypatch.setenv("VLLM_CAPTURE_NATIVE_LLAMA", value)
    native_models.register()
    assert _target("LlamaForCausalLM") == before


def test_entry_points_are_declared():
    root = Path(__file__).resolve().parents[3]
    eps = tomllib.loads((root / "pyproject.toml").read_text())["project"][
        "entry-points"
    ]
    assert (
        eps["vllm.general_plugins"]["capture_native_models"]
        == "vllm.v1.capture.native_models:register"
    )
    assert set(eps["vllm.capture_consumers"]) == {"filesystem", "logging"}
