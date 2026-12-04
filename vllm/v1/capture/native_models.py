# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route architectures back to vLLM-native modelling code that carries the
capture/steering taps.

REPLAY (capture-on-upstream-ad1b88ff): upstream moved ``LlamaForCausalLM`` to
the Transformers modelling backend (#66547, 0108707434, 2026-11-17). The
Transformers backend runs the HF decoder layers, which have no
``apply_layer_steering`` / ``maybe_capture_residual`` call sites, so capture
and steering silently do nothing for Llama there. ``llama.py`` still exists
upstream (other models subclass it) and still has the fork's taps, so we
re-register it.

``ModelRegistry.register_model`` overwrites the built-in entry (it logs a
warning). Wire this as a general plugin so it runs in every process::

    [project.entry-points."vllm.general_plugins"]
    capture_native_models = "vllm.v1.capture.native_models:register"

It is a no-op unless ``VLLM_CAPTURE_NATIVE_LLAMA`` is unset or truthy, so it
can be disabled without uninstalling.
"""

from __future__ import annotations

import os

# Architecture -> "module:Class" of the native implementation with taps.
NATIVE_CAPTURE_MODELS: dict[str, str] = {
    "LlamaForCausalLM": "vllm.model_executor.models.llama:LlamaForCausalLM",
    # decapoda-research/llama-* alias, also dropped from the native registry.
    "LLaMAForCausalLM": "vllm.model_executor.models.llama:LlamaForCausalLM",
}


def register() -> None:
    if os.environ.get("VLLM_CAPTURE_NATIVE_LLAMA", "1").lower() in ("0", "false"):
        return
    from vllm import ModelRegistry

    for arch, target in NATIVE_CAPTURE_MODELS.items():
        ModelRegistry.register_model(arch, target)
