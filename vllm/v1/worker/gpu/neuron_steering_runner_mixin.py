# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model Runner V2 control plane for per-request neuron steering.

Per-request ``(k, percentile index, c)`` is parsed once at admission and
expanded per scheduled token into the persistent ``nsteer_{k,q,c}`` vectors
shared by the steerable MLPs. The vectors are zeroed past the live tokens
(cudagraph padding) and once on the steered -> unsteered transition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


class NeuronSteeringRunnerMixin:
    def _init_neuron_steering_state(self) -> None:
        nsteer_cfg = getattr(self.vllm_config, "neuron_steering_config", None)
        self._nsteer_parse = nsteer_cfg.parse if nsteer_cfg else None
        self._nsteer_enabled = bool(nsteer_cfg)
        self._nsteer_reqs: dict[str, tuple[int, int, float]] = {}
        self._nsteer_vecs: tuple[torch.Tensor, ...] | None = None
        self._nsteer_pinned: tuple[torch.Tensor, ...] | None = None
        self._nsteer_resolved = False
        self._nsteer_dirty = False

    def _neuron_steering_add_request(self, new_req_data: NewRequestData) -> None:
        if not self._nsteer_enabled:
            return
        self._nsteer_reqs.pop(new_req_data.req_id, None)
        sp = new_req_data.sampling_params
        spec = getattr(sp, "neuron_steering", None) if sp is not None else None
        if spec and self._nsteer_parse is not None:
            k, q, c = self._nsteer_parse(spec)
            if k:
                self._nsteer_reqs[new_req_data.req_id] = (k, q, c)

    def _neuron_steering_finish_requests(self, req_ids: set[str] | list[str]) -> None:
        if not self._nsteer_enabled:
            return
        for req_id in req_ids:
            self._nsteer_reqs.pop(req_id, None)

    @torch.inference_mode()
    def _update_neuron_steering_index(
        self, scheduler_output: SchedulerOutput, input_batch: InputBatch
    ) -> None:
        if not self._nsteer_enabled:
            return
        if not self._nsteer_resolved:
            from vllm.model_executor.layers.neuron_steering import NSTEER_TOKEN_ATTRS
            from vllm.utils.platform_utils import is_pin_memory_available

            self._nsteer_resolved = True
            pin = is_pin_memory_available()
            for m in self.get_model().modules():
                if hasattr(m, NSTEER_TOKEN_ATTRS[0]):
                    self._nsteer_vecs = tuple(getattr(m, a) for a in NSTEER_TOKEN_ATTRS)
                    self._nsteer_pinned = tuple(
                        torch.zeros(v.shape[0], dtype=v.dtype, pin_memory=pin)
                        for v in self._nsteer_vecs
                    )
                    break
        vecs, pinned = self._nsteer_vecs, self._nsteer_pinned
        if vecs is None or pinned is None:
            return
        num_reqs = input_batch.num_reqs
        req_ids = input_batch.req_ids
        reqs = self._nsteer_reqs
        if not reqs or not any(req_ids[i] in reqs for i in range(num_reqs)):
            if self._nsteer_dirty:
                for v in vecs:
                    v.zero_()
                self._nsteer_dirty = False
            return
        counts = np.fromiter(
            (
                scheduler_output.num_scheduled_tokens.get(req_ids[i], 0)
                for i in range(num_reqs)
            ),
            dtype=np.int64,
            count=num_reqs,
        )
        per_req = [reqs.get(req_ids[i], (0, 0, 0.0)) for i in range(num_reqs)]
        cols = (
            np.fromiter((r[0] for r in per_req), dtype=np.int64, count=num_reqs),
            np.fromiter((r[1] for r in per_req), dtype=np.int64, count=num_reqs),
            np.fromiter((r[2] for r in per_req), dtype=np.float32, count=num_reqs),
        )
        for v, pin_buf, col in zip(vecs, pinned, cols):
            expanded = np.repeat(col, counts)
            n = min(int(expanded.shape[0]), v.shape[0])
            pin_buf[:n].copy_(torch.from_numpy(expanded[:n]))
            v[:n].copy_(pin_buf[:n], non_blocking=True)
            if n < v.shape[0]:
                v[n:].zero_()
        self._nsteer_dirty = True
