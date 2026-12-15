# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Test-only scheduler that records what each step scheduled (S4 control-vs-control).

``AsyncScheduler`` (what these servers use by default) plus one JSON line per non-empty step appended to
``$A2_SCHEDULE_LOG``: ``{"t": ..., "step": [[prompt tag, tokens scheduled], ...]}`` sorted, where the prompt tag is a
short hash of the request's prompt token ids (known when the request is first scheduled). Request ids differ between
runs, the tags do not. Loaded with ``--scheduler-cls schedule_log.LoggingScheduler`` and ``PYTHONPATH`` set to this
directory; it changes no scheduling decision.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

from vllm.v1.core.sched.async_scheduler import AsyncScheduler


class LoggingScheduler(AsyncScheduler):
    def schedule(self, *args, **kwargs):
        out = super().schedule(*args, **kwargs)
        path = os.environ.get("A2_SCHEDULE_LOG")
        if path and out.num_scheduled_tokens:
            tags = self.__dict__.setdefault("_a2_tags", {})
            for r in out.scheduled_new_reqs:
                digest = hashlib.sha256(str(list(r.prompt_token_ids)).encode())
                tags[r.req_id] = digest.hexdigest()[:8]
            step = sorted(
                [tags.get(rid, "?"), n] for rid, n in out.num_scheduled_tokens.items()
            )
            with open(path, "a") as f:
                f.write(json.dumps({"t": time.time(), "step": step}) + "\n")
        return out
