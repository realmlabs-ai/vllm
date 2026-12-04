# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Filesystem capture consumer — streams captured activations to disk
via ``ActivationWriter``.

Implements ``CaptureSink`` directly (bypasses ``CaptureConsumer`` /
``_BatchedAdapter``) because long captures must not be buffered in
memory. Each ``CaptureChunk`` is converted to bytes and submitted as a
``WriteTask``; ``CaptureFinalize`` produces a ``FinalizeTask`` with
sidecar JSON.

See ``docs/design/capture_consumers.md`` for the rationale.
"""

from __future__ import annotations

import logging
import pathlib
import threading
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from vllm.v1.capture.consumers.filesystem.types import (
    FilesystemCaptureRequest,
    FilesystemConsumerParams,
)
from vllm.v1.capture.consumers.filesystem.writer import (
    ActivationWriter,
    FinalizeTask,
    WriteTask,
)
from vllm.v1.capture.errors import CaptureValidationError
from vllm.v1.capture.types import (
    CaptureChunk,
    CaptureFinalize,
    CaptureKey,
    CaptureResult,
    CaptureSpec,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.capture.types import CaptureContext, HookName, PositionSelector

logger = logging.getLogger(__name__)


def _parse_params(params: dict[str, Any]) -> FilesystemConsumerParams:
    """Parse a raw ``params`` dict into ``FilesystemConsumerParams``.

    Only extracts known fields; unknown keys are silently ignored so
    forward-compatible config additions don't break old consumers.
    """
    if "root" not in params:
        raise ValueError(
            "FilesystemConsumer requires a 'root' parameter pointing "
            "to the output directory."
        )
    return FilesystemConsumerParams(
        root=str(params["root"]),
        writer_threads=int(params.get("writer_threads", 4)),
        queue_size=int(params.get("queue_size", 1024)),
        timeout_seconds=float(params.get("timeout_seconds", 30.0)),
        on_collision=str(params.get("on_collision", "overwrite")),
        fd_cache_size=int(params.get("fd_cache_size", 256)),
        fsync=bool(params.get("fsync", True)),
        atomic_publish=bool(params.get("atomic_publish", True)),
        coalesce_max_bytes=int(params.get("coalesce_max_bytes", 1 << 20)),
        # Kept raw (dict or string DSL); resolved against the model's layer
        # count in ``FilesystemConsumer.__init__`` (where ``all`` needs it).
        global_hooks=params.get("global_hooks"),
        global_positions=params.get("global_positions", "all_prompt"),
        default_tag=str(params.get("default_tag", "default")),
    )


# Hook points that have a real model forward tap; mirrors
# ``filesystem.validation._VALID_HOOK_NAMES``. Redeclared here (not
# imported) to keep ``_parse_params`` torch/pydantic-free. Keep this set in
# sync with ``_VALID_HOOK_NAMES`` -- they must list the same hook points.
_VALID_GLOBAL_HOOK_NAMES: frozenset[str] = frozenset(
    ("pre_attn", "post_attn", "post_block", "post_norm")
)


def _resolve_layer_spec(spec: Any, num_layers: int, hook_name: str) -> list[int]:
    """Resolve one hook's layer spec into a sorted, de-duped index list.

    ``spec`` is either an explicit list/tuple of ints, or a string:
    ``"all"`` | ``"<a>-<b>"`` (inclusive range) | ``"<i>.<j>.<k>"``
    (dot-separated list) | ``"<i>"`` (single). The dot/range/``all`` forms
    keep the value comma-free so it survives the ``--capture-consumers
    name:k=v,k=v`` CLI shorthand.
    """
    if isinstance(spec, str):
        s = spec.strip()
        if not s:
            raise ValueError(f"global_hooks[{hook_name!r}] has an empty layer spec")
        if s == "all":
            layers = list(range(num_layers))
        elif "-" in s:
            lo_s, _, hi_s = s.partition("-")
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                raise ValueError(
                    f"global_hooks[{hook_name!r}] range {s!r} must be '<int>-<int>'"
                ) from None
            layers = list(range(lo, hi + 1))
        else:
            try:
                layers = [int(x) for x in s.split(".")]
            except ValueError:
                raise ValueError(
                    f"global_hooks[{hook_name!r}] layer spec {s!r} must be 'all', "
                    f"'<a>-<b>', or dot-separated ints (e.g. '1.5.9')"
                ) from None
    elif isinstance(spec, (list, tuple)):
        layers = []
        for x in spec:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(
                    f"global_hooks[{hook_name!r}] entries must be ints, "
                    f"got {type(x).__name__}"
                )
            layers.append(x)
    else:
        raise ValueError(
            f"global_hooks[{hook_name!r}] must be a list of ints or a layer-spec "
            f"string, got {type(spec).__name__}"
        )
    if not layers:
        raise ValueError(f"global_hooks[{hook_name!r}] resolved to no layers")
    for layer in layers:
        if layer < 0:
            raise ValueError(
                f"global_hooks[{hook_name!r}] layer {layer} must be non-negative"
            )
        if layer >= num_layers:
            raise ValueError(
                f"global_hooks[{hook_name!r}] layer {layer} is out of range for a "
                f"model with {num_layers} layers"
            )
    return sorted(set(layers))


def _resolve_global_hooks(raw: Any, num_layers: int) -> dict[str, list[int]] | None:
    """Resolve the ``global_hooks`` param into ``{hook: [layers]}`` or None.

    Accepts either form:

    - a **dict** ``{hook: layers}`` where ``layers`` is a list of ints or a
      layer-spec string (``"all"`` / ``"0-17"`` / ``"1.5.9"``); or
    - a **string** in the CLI-safe DSL ``"<hook>:<layers>[;<hook>:<layers>]"``
      (e.g. ``"post_block:all"`` or ``"pre_attn:0-17;post_block:20"``).

    ``None``/empty disables the global spec (legacy per-request-only
    behavior). ``num_layers`` is the model's total decoder-layer count, used
    to expand ``all``.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        items: list[tuple[str, Any]] = []
        for part in text.split(";"):
            part = part.strip()
            if not part:
                continue
            hook, sep, layerspec = part.partition(":")
            if not sep or not layerspec.strip():
                raise ValueError(
                    f"global_hooks entry {part!r} must be '<hook>:<layers>'"
                )
            items.append((hook.strip(), layerspec.strip()))
    elif isinstance(raw, dict):
        if not raw:
            return None
        items = list(raw.items())
    else:
        raise ValueError(
            f"global_hooks must be a dict or a '<hook>:<layers>' string, "
            f"got {type(raw).__name__}"
        )
    parsed: dict[str, list[int]] = {}
    for hook_name, layerspec in items:
        if hook_name not in _VALID_GLOBAL_HOOK_NAMES:
            raise ValueError(
                f"global_hooks key {hook_name!r} is not a valid hook point; "
                f"valid names: {sorted(_VALID_GLOBAL_HOOK_NAMES)}"
            )
        parsed[hook_name] = _resolve_layer_spec(layerspec, num_layers, hook_name)
    return parsed or None


class FilesystemConsumer:
    """Capture consumer that streams activations to the filesystem.

    Implements the ``CaptureSink`` protocol directly. Wraps the
    in-package ``ActivationWriter`` thread pool.

    Path layout: ``{root}/{tag_slug}/{request_id_slug}/{layer}_{hook}.bin``
    """

    location: Literal["worker", "driver"] = "worker"
    reads_client_spec: ClassVar[bool] = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        params: dict[str, Any],
    ) -> None:
        self._vllm_config = vllm_config
        self._params = _parse_params(params)
        # Consumer-level global capture spec (CUDA-graph-safe path). Built
        # once at construction from ``global_hooks``/``global_positions``;
        # ``None`` keeps the legacy per-request-only behavior. When set, the
        # manager captures every request uniformly via the persistent-buffer
        # path and files are named by the engine request id under
        # ``default_tag`` (see :meth:`_resolve_chunk_slugs`).
        self._global_spec: CaptureSpec | None = None
        if self._params.global_hooks:
            num_layers = self._vllm_config.model_config.get_total_num_hidden_layers()
            resolved = _resolve_global_hooks(self._params.global_hooks, num_layers)
            if resolved is not None:
                self._global_spec = CaptureSpec(
                    hooks=cast("dict[HookName, list[int]]", resolved),
                    positions=cast("PositionSelector", self._params.global_positions),
                )
        # ``expanduser`` so ``root=~/path`` works: a shell does not expand the
        # ``~`` in ``--capture-consumers filesystem:root=~/path`` (it is not at
        # a word boundary), so the literal ``~`` would otherwise become a
        # directory under the server's cwd.
        self._root = pathlib.Path(self._params.root).expanduser()
        self._writer = ActivationWriter(
            root=self._root,
            num_threads=self._params.writer_threads,
            queue_size=self._params.queue_size,
            timeout_seconds=self._params.timeout_seconds,
            on_collision=self._params.on_collision,  # type: ignore[arg-type]
            fd_cache_size=self._params.fd_cache_size,
            fsync=self._params.fsync,
            atomic_publish=self._params.atomic_publish,
            coalesce_max_bytes=self._params.coalesce_max_bytes,
        )
        # Lock protecting _key_paths which tracks the slug-based path
        # components per CaptureKey for use at finalize time.
        self._lock = threading.Lock()
        self._key_paths: dict[CaptureKey, tuple[str, str]] = {}
        # Slug components recorded at admission time, keyed by
        # ``vllm_internal_request_id``. The framework's ``CaptureSpec``
        # only carries ``(hooks, positions)``, so the per-request
        # ``tag`` and ``request_id`` from the client's
        # ``FilesystemCaptureRequest`` would otherwise be lost between
        # ``validate_client_spec`` and ``submit_chunk``/``submit_finalize``.
        # Looked up by ``str(_request_id)`` because ``CaptureKey``'s
        # request-id component carries that string form.
        self._request_slugs: dict[str, tuple[str, str]] = {}
        # Logical dtype string per key (per_file), captured from the
        # first chunk so the finalize sidecar is self-describing.
        self._key_dtype: dict[CaptureKey, str] = {}
        # Total captured rows per key, accumulated across chunks. Used
        # to write ``shape`` into the sidecar JSON at finalize time so
        # readers can ``np.frombuffer`` the .bin without recomputing
        # from filesize / hidden_size externally.
        self._key_shapes: dict[CaptureKey, list[int]] = {}
        # Per writer-key events set by _on_write_result when a result
        # goes terminal. Keyed by writer-side (str, int, str) tuples.
        self._wait_lock = threading.Lock()
        self._wait_events: dict[tuple[str, int, str], threading.Event] = {}
        self._writer.add_status_callback(self._on_write_result)

    # ------------------------------------------------------------------
    # CaptureSink protocol
    # ------------------------------------------------------------------

    def global_capture_spec(self) -> CaptureSpec | None:
        """Return the consumer-level global capture spec, if configured.

        When ``global_hooks`` is set the consumer advertises a uniform
        ``CaptureSpec`` so every request is captured via the manager's
        CUDA-graph-safe persistent-buffer path (no force-eager). Returns
        ``None`` otherwise, preserving the legacy per-request behavior where
        capture is driven only by ``SamplingParams.capture``.
        """
        return self._global_spec

    @classmethod
    def declared_graphsafe_keys(cls, params: dict[str, Any]) -> list[str]:
        """Graph-safe keys declared via the ``graphsafe_keys`` param.

        Accepts a list of ``layer:hook`` shorthands or a single
        ``';'``-separated string (``,`` already separates CLI params), e.g.
        ``filesystem:root=/x,graphsafe_keys=12:post_block;20:post_block`` or
        ``{"graphsafe_keys": ["all:post_block"]}``. These per-request taps then
        run graph-safe without a separate ``--capture-graphsafe-key`` flag.
        """
        raw = params.get("graphsafe_keys")
        if not raw:
            return []
        if isinstance(raw, str):
            return [part.strip() for part in raw.split(";") if part.strip()]
        return [str(part).strip() for part in raw if str(part).strip()]

    def validate_client_spec(
        self,
        raw_spec: Any,
        ctx: CaptureContext,
    ) -> CaptureSpec:
        """Validate a per-request ``FilesystemCaptureRequest``.

        Accepts either a ``FilesystemCaptureRequest`` dataclass or a
        plain dict with the same fields.
        """
        if isinstance(raw_spec, dict):
            raw_spec = FilesystemCaptureRequest(**raw_spec)
        if not isinstance(raw_spec, FilesystemCaptureRequest):
            raise TypeError(
                f"Expected FilesystemCaptureRequest or dict, "
                f"got {type(raw_spec).__name__}"
            )
        # Lazy import to avoid pulling in pydantic (via vllm.config) at
        # module load time — keeps the consumer importable in lightweight
        # test environments.
        from vllm.v1.capture.consumers.filesystem.validation import (
            slug_path_components,
            validate_filesystem_request,
        )

        spec = validate_filesystem_request(raw_spec, self._vllm_config, ctx)
        # Record the slugs keyed by vllm_internal_request_id. The
        # ``CaptureSpec`` we return only carries hooks+positions; we
        # need the tag/request_id again at submit time to build the
        # correct on-disk path. Slugging happens here (admission) so
        # invalid slugs surface as a HTTP 400 rather than silently
        # falling through to ``"default"``.
        tag_slug, request_id_slug = slug_path_components(raw_spec)

        if raw_spec.layout not in (None, "per_file"):
            raise CaptureValidationError(
                f"capture.layout must be 'per_file', got {raw_spec.layout!r}"
            )

        with self._lock:
            self._request_slugs[str(ctx.vllm_internal_request_id)] = (
                tag_slug,
                request_id_slug,
            )
        return spec

    # ------------------------------------------------------------------
    # Key helpers
    # ------------------------------------------------------------------

    def _resolve_chunk_slugs(
        self, req_str: str, chunk: CaptureChunk
    ) -> tuple[str, str]:
        """Slug priority: chunk.metadata override → admission record →
        ``(default_tag, req)`` fallback.

        The fallback path is what global-driven (non-validated) requests
        take: no ``FilesystemCaptureRequest`` was admitted, so the consumer
        names files by the engine request id under the consumer's
        ``default_tag``."""
        with self._lock:
            recorded = self._request_slugs.get(req_str)
        fallback_tag, fallback_req = recorded or (self._params.default_tag, req_str)
        return (
            chunk.metadata.get("tag_slug", fallback_tag),
            chunk.metadata.get("request_id_slug", fallback_req),
        )

    @staticmethod
    def _tensor_to_bytes(tensor: Any) -> tuple[bytes, int, int, str]:
        """Return ``(raw_bytes, rows, hidden, logical_dtype_str)``.

        bf16 is viewed as uint16 before numpy (numpy has no native bf16),
        matching the on-disk spec; the *logical* dtype string ("bfloat16")
        is still reported so the sidecar stays self-describing.
        """
        import torch as _torch

        dtype_str = str(tensor.dtype).removeprefix("torch.")
        view = tensor.view(_torch.uint16) if tensor.dtype == _torch.bfloat16 else tensor
        rows, hidden = int(tensor.shape[0]), int(tensor.shape[1])
        return view.numpy().tobytes(), rows, hidden, dtype_str

    # ------------------------------------------------------------------
    # submit_chunk
    # ------------------------------------------------------------------

    def submit_chunk(self, chunk: CaptureChunk) -> None:
        """Convert a ``CaptureChunk`` to bytes and submit a ``WriteTask``."""
        self._submit_chunk_per_file(chunk, str(chunk.key[0]))

    def submit_chunk_batch(self, chunks: list[CaptureChunk]) -> None:
        """Submit one dispatch step's chunks."""
        for chunk in chunks:
            self.submit_chunk(chunk)

    def _submit_chunk_per_file(self, chunk: CaptureChunk, req_str: str) -> None:
        key = chunk.key
        _request_id, layer_idx, hook_name = key
        tag_slug, request_id_slug = self._resolve_chunk_slugs(req_str, chunk)
        tensor_bytes, rows, hidden, dtype_str = self._tensor_to_bytes(chunk.tensor)

        # Cache slug paths and accumulate the row count / dtype so the
        # finalize sidecar carries an accurate, self-describing layout.
        with self._lock:
            if key not in self._key_paths:
                self._key_paths[key] = (tag_slug, request_id_slug)
            self._key_dtype.setdefault(key, dtype_str)
            existing = self._key_shapes.get(key)
            if existing is None:
                self._key_shapes[key] = [rows, hidden]
            else:
                existing[0] += rows
                if hidden != existing[1]:
                    logger.warning(
                        "hidden-size mismatch across chunks for key=%s: "
                        "expected %d, got %d",
                        key,
                        existing[1],
                        hidden,
                    )

        bin_path = (
            self._root / tag_slug / request_id_slug / f"{layer_idx}_{hook_name}.bin"
        )
        self._writer.submit(
            WriteTask(
                path=bin_path,
                payload=tensor_bytes,
                append=True,
                key=(req_str, layer_idx, hook_name),
            )
        )

    # ------------------------------------------------------------------
    # submit_finalize
    # ------------------------------------------------------------------

    def submit_finalize(self, finalize: CaptureFinalize) -> None:
        """Finalize one capture key: publish its sidecar."""
        key = finalize.key
        req_str = str(key[0])
        _request_id, layer_idx, hook_name = key

        with self._lock:
            path_info = self._key_paths.pop(key, None)
            shape_info = self._key_shapes.pop(key, None)
            dtype_str = self._key_dtype.pop(key, None)
            recorded = self._request_slugs.get(req_str)

        if path_info is not None:
            tag_slug, request_id_slug = path_info
        elif recorded is not None:
            tag_slug, request_id_slug = recorded
        else:
            tag_slug, request_id_slug = self._params.default_tag, req_str

        tag_slug = finalize.sidecar.get("tag_slug", tag_slug)
        request_id_slug = finalize.sidecar.get("request_id_slug", request_id_slug)

        bin_path = (
            self._root / tag_slug / request_id_slug / f"{layer_idx}_{hook_name}.bin"
        )
        sidecar_path = bin_path.with_suffix(".json")

        sidecar_payload: dict[str, Any] = {
            "request_id": req_str,
            # Client-supplied request id (always present in the sidecar):
            # makes every written file mappable to the client's request even
            # when no custom per-request request_id slug was set. Falls back
            # to the internal id if unavailable.
            "client_request_id": finalize.sidecar.get("client_request_id", req_str),
            "layer": layer_idx,
            "hook": hook_name,
        }
        sidecar_payload.update(finalize.sidecar)
        if shape_info is not None:
            sidecar_payload["shape"] = list(shape_info)
        if dtype_str is not None:
            sidecar_payload["dtype"] = dtype_str

        self._writer.submit(
            FinalizeTask(
                bin_path=bin_path,
                sidecar_path=sidecar_path,
                sidecar_payload=sidecar_payload,
                key=(req_str, layer_idx, hook_name),
            )
        )

    def get_result(self, key: CaptureKey) -> CaptureResult | None:
        """Map the writer's ``WriteResult`` to a ``CaptureResult``."""
        write_result = self._writer.get_result((str(key[0]), key[1], key[2]))
        if write_result is None:
            return None

        error_str: str | None = None
        if write_result.error is not None:
            error_str = str(write_result.error)

        payload: list[str] | None = None
        if write_result.bin_path is not None:
            paths = [str(write_result.bin_path)]
            if write_result.sidecar_path is not None:
                paths.append(str(write_result.sidecar_path))
            payload = paths

        return CaptureResult(
            key=key,
            status=write_result.status,
            error=error_str,
            payload=payload,
        )

    def wait_for_result(
        self,
        key: CaptureKey,
        timeout: float,
    ) -> CaptureResult | None:
        """Block up to ``timeout`` seconds for the terminal result for ``key``.

        Uses a per-key :class:`threading.Event` that
        :meth:`_on_write_result` sets when the underlying
        ``ActivationWriter`` worker transitions the result to a terminal
        status.  If the result is already terminal on entry the method
        returns immediately without waiting.
        """
        writer_key = (str(key[0]), key[1], key[2])

        with self._wait_lock:
            wr = self._writer.get_result(writer_key)
            if wr is not None and wr.status in ("ok", "error"):
                return self.get_result(key)
            event = self._wait_events.setdefault(writer_key, threading.Event())

        event.wait(timeout=timeout)
        return self.get_result(key)

    def _on_write_result(self, write_result: Any) -> None:
        """Status callback fired by ``ActivationWriter`` on terminal transitions.

        Called outside ``ActivationWriter._results_lock`` (see the
        ``fired`` list pattern in ``_record_ok`` / ``_record_error``).
        Sets the per-key event so any thread blocked in
        :meth:`wait_for_result` can wake up.
        """
        if write_result.status in ("ok", "error"):
            with self._wait_lock:
                event = self._wait_events.pop(write_result.key, None)
            if event is not None:
                event.set()

    def shutdown(self, timeout: float = 30.0) -> None:
        """Drain the underlying writer."""
        self._writer.shutdown(timeout=timeout)
