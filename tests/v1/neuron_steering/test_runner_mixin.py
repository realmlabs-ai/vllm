# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks of the Model Runner V2 control plane for neuron steering.

The runner turns each request's spec into per-token ``(k, q, c)`` vectors shared
by every steerable MLP: a token only ever sees its own request's values, vectors
are zero past the live tokens and after the last steered request leaves.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from vllm.config.neuron_steering import NeuronSteeringConfig, _validate
from vllm.model_executor.layers.neuron_steering import (
    NSTEER_ATTRS,
    NSTEER_TOKEN_ATTRS,
    share_neuron_steering_index,
)
from vllm.v1.worker.gpu.neuron_steering_runner_mixin import NeuronSteeringRunnerMixin

MAX_TOKENS = 16
RANKING = {
    "neurons": [[1, 2], [1, 3], [2, 4]],
    "s": [1, -1, 1],
    "qA": [sorted(float(i) * 0.1 for i in range(101)) for _ in range(3)],
}
CFG = NeuronSteeringConfig(**dict(zip(("neurons", "s", "qa"), _validate(RANKING))))
SPEC_A = "reflect:top2:0.5:4:all"
SPEC_B = "amplify:top3:0.9:2:all"


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        for a in NSTEER_ATTRS:
            self.register_buffer(a, torch.zeros(1), persistent=False)


class _Runner(NeuronSteeringRunnerMixin):
    def __init__(self, cfg, model):
        self.vllm_config = SimpleNamespace(neuron_steering_config=cfg)
        self._model = model
        self._init_neuron_steering_state()

    def get_model(self):
        return self._model


def _model():
    model = nn.Module()
    model.mlps = nn.ModuleList([_Mlp(), _Mlp()])
    vecs = share_neuron_steering_index(list(model.mlps), MAX_TOKENS)
    return model, vecs


def _new_req(req_id, spec):
    sp = SimpleNamespace(neuron_steering=spec) if spec is not None else None
    return SimpleNamespace(req_id=req_id, sampling_params=sp)


def _step(runner, counts):
    """Run one step over ``counts`` (req_id -> scheduled tokens), in dict order.

    The batch carries the forward's token layout: request ``i`` owns the tokens
    ``query_start_loc[i]:query_start_loc[i + 1]``.
    """
    batch = SimpleNamespace(
        num_reqs=len(counts),
        req_ids=list(counts),
        query_start_loc_np=np.concatenate(([0], np.cumsum(list(counts.values())))),
    )
    runner._update_neuron_steering_index(batch)


def _values(vecs):
    return [v.clone() for v in vecs]


@pytest.fixture(autouse=True)
def _no_pinned_memory(monkeypatch):
    # These tests run on CPU; the platform may still report pinning as available.
    monkeypatch.setattr(
        "vllm.utils.platform_utils.is_pin_memory_available", lambda: False
    )


@pytest.fixture
def runner_and_vecs():
    model, vecs = _model()
    return _Runner(CFG, model), vecs, model


def test_tokens_get_their_own_requests_values(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    runner._neuron_steering_add_request(_new_req("plain", None))
    runner._neuron_steering_add_request(_new_req("b", SPEC_B))
    _step(runner, {"a": 3, "plain": 2, "b": 1})
    k, q, c = _values(vecs)
    ka, qa_, ca = CFG.parse(SPEC_A)
    kb, qb, cb = CFG.parse(SPEC_B)
    assert k.tolist() == [ka] * 3 + [0] * 2 + [kb] + [0] * (MAX_TOKENS - 6)
    assert q.tolist()[:6] == [qa_] * 3 + [0] * 2 + [qb]
    assert c.tolist()[:6] == pytest.approx([ca] * 3 + [0.0] * 2 + [cb])
    assert not q[6:].any() and not c[6:].any()


def test_batch_neighbours_do_not_change_a_requests_values(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    runner._neuron_steering_add_request(_new_req("b", SPEC_B))
    _step(runner, {"a": 2, "b": 3})
    together = _values(vecs)
    _step(runner, {"b": 3, "a": 2})
    swapped = _values(vecs)
    _step(runner, {"a": 2})
    alone = _values(vecs)
    for v_t, v_s, v_a in zip(together, swapped, alone):
        assert torch.equal(v_t[:2], v_a[:2])  # a, first in the batch
        assert torch.equal(v_s[3:5], v_a[:2])  # a, last in the batch
    assert not any(v[2:].any() for v in alone)


def test_vectors_zeroed_once_when_last_steered_request_leaves(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 4})
    assert vecs[0][:4].any()
    runner._neuron_steering_finish_requests({"a"})
    _step(runner, {"x": 4})
    assert not any(v.any() for v in vecs)
    # Nothing steered, nothing dirty: later steps leave the vectors alone.
    vecs[0][0] = 7
    _step(runner, {"x": 4})
    assert vecs[0][0] == 7


def test_readding_a_request_replaces_its_spec(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    runner._neuron_steering_add_request(_new_req("a", SPEC_B))
    _step(runner, {"a": 1})
    assert vecs[0][0] == CFG.parse(SPEC_B)[0]
    runner._neuron_steering_add_request(_new_req("a", None))
    _step(runner, {"a": 1})
    assert not any(v.any() for v in vecs)


def test_more_tokens_than_buffer_are_clipped(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": MAX_TOKENS + 5})
    assert (vecs[0] == CFG.parse(SPEC_A)[0]).all()


def test_disabled_without_a_ranking():
    model, vecs = _model()
    runner = _Runner(None, model)
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 3})
    assert not any(v.any() for v in vecs)
    assert runner._nsteer_reqs == {}


def test_model_without_steerable_mlps_is_a_no_op():
    runner = _Runner(CFG, nn.Module())
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 3})  # must not raise


def test_vectors_are_the_ones_the_mlps_read(runner_and_vecs):
    runner, vecs, model = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 2})
    for mlp in model.mlps:
        for attr, v in zip(NSTEER_TOKEN_ATTRS, vecs):
            assert getattr(mlp, attr) is v


def test_layout_comes_from_the_batch_not_from_request_order(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    runner._neuron_steering_add_request(_new_req("b", SPEC_B))
    runner._neuron_steering_add_request(_new_req("idle", SPEC_A))
    # b first, a second, an admitted steered request with no tokens this step.
    batch = SimpleNamespace(
        num_reqs=3,
        req_ids=["b", "a", "idle"],
        # One extra trailing entry, as in a padded batch, must be ignored.
        query_start_loc_np=np.array([0, 2, 5, 5, 9]),
    )
    runner._update_neuron_steering_index(batch)
    ka, kb = CFG.parse(SPEC_A)[0], CFG.parse(SPEC_B)[0]
    assert vecs[0].tolist() == [kb] * 2 + [ka] * 3 + [0] * (MAX_TOKENS - 5)


def test_preempted_request_is_steered_again_when_readmitted(runner_and_vecs):
    runner, vecs, _ = runner_and_vecs
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 2, "other": 1})
    steered = _values(vecs)
    assert steered[0][:2].any()

    # Preemption drops the spec; the request is then absent from the batch.
    runner._neuron_steering_finish_requests({"a"})
    _step(runner, {"other": 1})
    assert not any(v.any() for v in vecs)
    # A resumed request that is not re-added would silently run unsteered.
    _step(runner, {"a": 2, "other": 1})
    assert not any(v.any() for v in vecs)

    # Resumption re-admits it as a new request, which re-parses its spec.
    runner._neuron_steering_add_request(_new_req("a", SPEC_A))
    _step(runner, {"a": 2, "other": 1})
    for before, after in zip(steered, vecs):
        assert torch.equal(before, after)
