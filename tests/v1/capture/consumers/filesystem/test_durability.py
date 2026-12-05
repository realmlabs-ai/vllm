# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Durability contract of the filesystem capture writer.

A capture's bytes are invisible at their final path until finalize, and finalize
fsyncs before it publishes: ``capture_wait`` may report a capture as done only
when it is both complete and durable.
"""

import json
import os
import threading

import pytest

from vllm.v1.capture.consumers.filesystem import writer as writer_mod
from vllm.v1.capture.consumers.filesystem.writer import (
    ActivationWriter,
    FinalizeTask,
    WriteTask,
)

KEY = ("req-1", 3, "post_block")
CHUNKS = [b"\x01" * 64, b"\x02" * 32, b"\x03" * 16]


def _writer(root, **kwargs):
    kwargs = {"num_threads": 1, "queue_size": 16, "timeout_seconds": 10.0} | kwargs
    w = ActivationWriter(root=root, **kwargs)
    done = threading.Event()
    w.add_status_callback(lambda r: done.set() if r.status in ("ok", "error") else None)
    return w, done


def _write_all(w, root, *, finalize=True):
    bin_path = root / "tag" / "req" / "3_post_block.bin"
    for chunk in CHUNKS:
        w.submit(WriteTask(path=bin_path, payload=chunk, append=True, key=KEY))
    if finalize:
        w.submit(
            FinalizeTask(
                bin_path=bin_path,
                sidecar_path=bin_path.with_suffix(".json"),
                sidecar_payload={"request_id": "req-1", "layer": 3},
                key=KEY,
            )
        )
    return bin_path


@pytest.fixture
def fsync_calls(monkeypatch):
    calls = []
    real = os.fsync
    monkeypatch.setattr(writer_mod.os, "fsync", lambda fd: (calls.append(fd), real(fd)))
    return calls


def test_finalize_publishes_complete_bytes_and_sidecar(tmp_path, fsync_calls):
    w, done = _writer(tmp_path)
    try:
        bin_path = _write_all(w, tmp_path)
        assert done.wait(10)
        result = w.get_result(KEY)
        assert result.status == "ok"
        assert bin_path.read_bytes() == b"".join(CHUNKS)
        assert json.loads(bin_path.with_suffix(".json").read_text())["layer"] == 3
        assert list(tmp_path.rglob("*.tmp")) == []
        assert fsync_calls, "finalize must fsync before publishing"
    finally:
        w.shutdown(timeout=5)


def test_bytes_not_visible_at_final_path_before_finalize(tmp_path):
    w, _ = _writer(tmp_path)
    try:
        bin_path = _write_all(w, tmp_path, finalize=False)
        w.shutdown(timeout=5)  # drains the queue without finalizing
        assert not bin_path.exists()
        assert not bin_path.with_suffix(".json").exists()
    finally:
        w.shutdown(timeout=5)


def test_fsync_can_be_disabled_but_publish_stays_atomic(tmp_path, fsync_calls):
    w, done = _writer(tmp_path, fsync=False)
    try:
        bin_path = _write_all(w, tmp_path)
        assert done.wait(10)
        assert w.get_result(KEY).status == "ok"
        assert bin_path.read_bytes() == b"".join(CHUNKS)
        assert not fsync_calls
        assert list(tmp_path.rglob("*.tmp")) == []
    finally:
        w.shutdown(timeout=5)
