# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Types for the filesystem capture consumer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FilesystemCaptureRequest:
    """Per-request client spec for the filesystem consumer.

    This is the raw shape that arrives via
    ``SamplingParams.capture["filesystem"]``. The consumer's
    ``validate_client_spec`` converts it into a ``CaptureSpec`` after
    delegating to the existing activation-storing admission validator.
    """

    request_id: str
    tag: str
    hooks: dict[str, Any]
    positions: str | list[int]
    # Only ``"per_file"`` (or ``None``) is accepted.
    layout: str | None = None
    # Optional ``layer_mix`` spec (with ``hooks["layer_mix"] == [0]``):
    # ``{"members": [[layer, hook], ...], "weights": [float, ...],
    # "norm": "layer_norm"}``. See :class:`vllm.v1.capture.types.LayerMix`.
    mix: dict[str, Any] | None = None


@dataclass
class FilesystemConsumerParams:
    """Consumer-level configuration parsed from ``params`` dict.

    Mirrors the ``ActivationWriter`` constructor arguments so the
    consumer can forward them without loss.
    """

    root: str
    writer_threads: int = 4
    queue_size: int = 1024
    # How long ``submit`` blocks on a full writer queue before raising. Short
    # so a wedged writer surfaces quickly rather than stalling for minutes;
    # the dispatch-queue overload policy is the primary backpressure path.
    timeout_seconds: float = 30.0
    on_collision: str = "overwrite"
    fd_cache_size: int = 256
    # fsync each file before its atomic rename. Durable but, on network
    # filesystems, the dominant finalize cost (a synchronous server
    # round-trip per file). Set False to trade crash-durability for
    # throughput; the atomic rename still gives readers complete files.
    fsync: bool = True
    # Publish via .tmp + atomic rename (True) or write straight to the
    # final path (False). False drops two rename metadata RPCs per
    # capture — the main small-capture throughput lever on NFS — at the
    # cost of atomic visibility. Requires on_collision='overwrite'.
    atomic_publish: bool = True
    # Merge consecutive same-key queued writes into one vectored write,
    # up to this many bytes. Amortizes per-write syscall/RTT overhead —
    # most effective for many small per-step appends to one file. 0 disables.
    coalesce_max_bytes: int = 1 << 20
    # ---- Global (consumer-level) capture spec ----
    #
    # When ``global_hooks`` is set, the consumer advertises a *global*
    # ``CaptureSpec`` (via ``global_capture_spec()``) so every request is
    # captured uniformly without a per-request ``SamplingParams.capture``.
    # A global spec rides the CUDA-graph-safe persistent-buffer path in the
    # manager, so filesystem capture no longer forces eager every step —
    # the ~4x cost the dynamic per-request gather incurs under cudagraph.
    #
    # ``global_hooks`` maps a hook-point name (``pre_attn`` / ``post_attn``
    # / ``post_block``) to its layers, given either as a dict or a CLI-safe
    # string DSL ``"<hook>:<layers>[;<hook>:<layers>]"``. Each hook's layers
    # may be a list of ints, or a layer-spec string ``"all"`` /
    # ``"<a>-<b>"`` (inclusive range) / ``"<i>.<j>.<k>"`` (dot list). So
    # ``{"post_block": "all"}``, ``{"pre_attn": [0, 17]}`` and
    # ``"pre_attn:0-17;post_block:20"`` are all valid. Resolved against the
    # model's layer count in ``FilesystemConsumer.__init__``. ``global_positions``
    # is the uniform position selector (``last_prompt`` / ``all_prompt`` /
    # ``all_generated`` / ``all`` / explicit ``list[int]``). ``None``
    # global_hooks keeps the legacy per-request-only behavior.
    #
    # Global-driven requests have no per-request ``tag``/``request_id``
    # (those come from a ``FilesystemCaptureRequest``), so their files are
    # named ``{root}/{default_tag}/{engine_request_id}/...`` — the engine
    # request id is threaded through the manager's dispatch path and used
    # as the per-request directory.
    global_hooks: dict[str, Any] | str | None = None
    global_positions: str | list[int] = "all_prompt"
    # Tag (directory) for global-driven captures and the fallback for any
    # request that reaches the consumer without an admission record. Defaults
    # to ``"default"`` to preserve the legacy fallback directory name; set it
    # when configuring global capture to give the run a meaningful tag.
    default_tag: str = "default"
