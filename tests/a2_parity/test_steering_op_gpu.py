# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA bf16 steering op equals the CPU op, eagerly and under a captured CUDA graph.

The CPU op is already pinned to Veer's formulas bit for bit by
``tests/v1/neuron_steering/test_op_cpu.py``; this carries that equality to the GPU.
"""

from __future__ import annotations

import pytest
import torch

import vllm.model_executor.layers.neuron_steering as ns
from vllm.config.neuron_steering import NeuronSteeringConfig, _validate

pytestmark = pytest.mark.a2_gpu

WIDTH, T = 256, 24
SPECS = [
    None,
    "reflect:top3:0.5:4:all",
    "amplify:top5:0.9:16:all",
    "reflect:top1:0.1:0:all",
    "amplify:top2:0.37:2.5:all",
    "reflect:top5:1:64:all",
    "amplify:top4:0:8:all",
]


@pytest.fixture(scope="module")
def cfg():
    g = torch.Generator().manual_seed(0)
    doc = {
        "neurons": [[3, 5], [4, 1], [3, 9], [3, 40], [4, 7]],
        "s": [1, -1, -1, 1, 1],
        "qA": [
            sorted((torch.randn(101, generator=g) * 0.5).tolist()) for _ in range(5)
        ],
    }
    n, s, qa = _validate(doc)
    return NeuronSteeringConfig(neurons=n, s=s, qa=qa)


def _vectors(cfg, device):
    k = torch.zeros(T, dtype=torch.long)
    q = torch.zeros(T, dtype=torch.long)
    c = torch.zeros(T)
    for t in range(T):
        sp = SPECS[t % len(SPECS)]
        if sp:
            k[t], q[t], c[t] = cfg.parse(sp)
    return k.to(device), q.to(device), c.to(device)


@pytest.mark.parametrize("layer", [3, 4])
def test_cuda_op_equals_cpu_op_eager_and_graph(cfg, layer, recorder):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(T, WIDTH, generator=g) * 2).to(torch.bfloat16)
    tables = ns.build_layer_tables(cfg, layer, WIDTH)
    k, q, c = _vectors(cfg, "cpu")
    want = ns.apply_neuron_steering(x, *tables, k, q, c)

    xd = x.cuda()
    td = [t.cuda() for t in tables]
    kd, qd, cd = _vectors(cfg, "cuda")
    assert torch.equal(ns.apply_neuron_steering(xd, *td, kd, qd, cd).cpu(), want)

    static = xd.clone()
    ns.apply_neuron_steering(static, *td, kd, qd, cd)  # warm-up outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = ns.apply_neuron_steering(static, *td, kd, qd, cd)
    static.copy_(xd)
    graph.replay()
    assert torch.equal(out.cpu(), want)
    recorder.add(
        "S1", **{f"layer{layer}": "bit-identical to the CPU op (eager and graph)"}
    )
