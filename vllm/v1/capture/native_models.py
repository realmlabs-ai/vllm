# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route architectures back to vLLM-native modelling code that carries the
capture taps.

Upstream serves ``LlamaForCausalLM`` through the Transformers modelling backend
(#66547). That backend runs the HF decoder layers, which have no
``maybe_capture_residual`` call sites, so capture silently does nothing for Llama
there. ``llama.py`` still exists upstream (other models subclass it) and carries
the taps, so ``register`` points the Llama architectures back at it.

``ModelRegistry.register_model`` overwrites the built-in entry (it logs a
warning). ``register`` runs as the ``capture_native_models`` entry point of the
``vllm.general_plugins`` group, so it applies in every process. It is a no-op when
``VLLM_CAPTURE_NATIVE_LLAMA`` is ``0``/``false``.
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
