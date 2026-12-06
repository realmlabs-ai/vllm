# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""CPU checks of the off-host persistence tool, in its local mode (no host, no network)."""

from __future__ import annotations

import json
import shutil

import pytest

from tests.a2_parity import persist

if shutil.which("rsync") is None:  # pragma: no cover
    pytest.skip("rsync not installed", allow_module_level=True)


@pytest.fixture
def tree(tmp_path):
    src = tmp_path / "art"
    (src / "a2-cap-x" / "a2" / "t").mkdir(parents=True)
    (src / "a2-cap-x" / "a2" / "t" / "16_post_block.bin").write_bytes(b"\x01" * 4096)
    (src / "logs").mkdir()
    (src / "a2_run.json").write_text('{"cases": {}}')
    (src / "logs" / "server.log").write_text("boot\n" * 100)
    return src


def run(src, dest, *extra):
    return persist.main(["sync", "--host", "", "--src", str(src), "--run-id", "r1", "--dest", str(dest),
                         "--stage", "s1", "--margin-gib", "0.001", *extra])  # fmt: skip


def test_sync_verifies_every_file_and_records_bulk_by_hash_only(tree, tmp_path, capsys):
    dest = tmp_path / "out"
    assert run(tree, dest) == 0
    receipt = json.loads(next((dest / "receipts").glob("s1-*.json")).read_text())
    assert (
        receipt["verified"]
        and receipt["files"] == 2
        and receipt["preflight"]["source_bytes"] > 0
    )
    assert (dest / "data" / "a2_run.json").exists()
    assert not (dest / "data" / "a2-cap-x").exists(), (
        "bulk captures are not copied by default"
    )
    bulk = (dest / "bulk-manifest.s1.txt").read_text()
    assert "16_post_block.bin" in bulk, "but their hashes are recorded"


def test_bulk_roots_nested_under_a_stage_dir_are_hashed_not_copied(tree, tmp_path):
    """A killed run leaves ``stage-*/a2-cap-*/**/*.bin.tmp``; rsync and the manifest must agree on it."""
    nested = tree / "stage-c1" / "a2-cap-y" / "a2" / "c1" / "0_pre_attn.bin.tmp"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"\x02" * 64)
    (tree / "stage-c1" / "c1.log").write_text("boot\n")
    dest = tmp_path / "out"
    assert run(tree, dest) == 0
    assert (dest / "data" / "stage-c1" / "c1.log").exists()
    assert not (dest / "data" / "stage-c1" / "a2-cap-y").exists()
    assert (
        "stage-c1/a2-cap-y/a2/c1/0_pre_attn.bin.tmp"
        in (dest / "bulk-manifest.s1.txt").read_text()
    )
    assert persist.is_bulk("s/a2-gate-z/f.bin") and not persist.is_bulk("s/a2-cap-y")


def test_include_bulk_copies_the_captures(tree, tmp_path):
    dest = tmp_path / "out"
    assert run(tree, dest, "--include-bulk") == 0
    assert (
        dest / "data" / "a2-cap-x" / "a2" / "t" / "16_post_block.bin"
    ).stat().st_size == 4096


def test_sync_is_resumable_and_picks_up_new_files(tree, tmp_path):
    dest = tmp_path / "out"
    assert run(tree, dest) == 0
    (tree / "late.json").write_text("{}")
    assert run(tree, dest) == 0
    assert (dest / "data" / "late.json").exists()


def test_a_full_disk_is_refused_before_copying(tree, tmp_path):
    dest = tmp_path / "out"
    assert run(tree, dest, "--margin-gib", "100000") == 6
    assert not (dest / "data" / "a2_run.json").exists()


def test_final_marker_and_teardown_guard(tree, tmp_path):
    dest = tmp_path / "out"
    base = ["--host", "", "--src", str(tree), "--run-id", "r1", "--dest", str(dest)]
    assert persist.main(["verify-final", *base]) == 6, (
        "no final copy yet: teardown refused"
    )
    assert run(tree, dest, "--final") == 0 and (dest / "FINAL_OK.json").exists()
    assert persist.main(["verify-final", *base]) == 0
    (tree / "a2_run.json").write_text(
        '{"cases": {"C1": {}}}'
    )  # the host changed after the final copy
    assert persist.main(["verify-final", *base]) == 6, (
        "stale final copy: teardown refused"
    )


def test_a_damaged_local_copy_fails_the_guard(tree, tmp_path):
    dest = tmp_path / "out"
    base = ["--host", "", "--src", str(tree), "--run-id", "r1", "--dest", str(dest)]
    assert run(tree, dest, "--final") == 0
    (dest / "data" / "logs" / "server.log").write_text("tampered")
    assert persist.main(["verify-final", *base]) == 6


def test_a_copy_that_differs_from_the_source_is_not_reported_ok(
    tree, tmp_path, monkeypatch
):
    dest = tmp_path / "out"
    real = persist.local_manifest
    monkeypatch.setattr(
        persist, "local_manifest", lambda root: {**real(root), "a2_run.json": "0" * 64}
    )
    assert run(tree, dest) == 6
    receipt = json.loads(next((dest / "receipts").glob("s1-*.json")).read_text())
    assert not receipt["verified"] and receipt["diff"]["hash_differs"] == [
        "a2_run.json"
    ]


@pytest.fixture
def ssh_shim(tmp_path, monkeypatch):
    """An ``ssh`` that skips its options and the host and runs the command locally, so the remote code
    paths (rsync over ssh, remote manifests) run for real without a network."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    shim = bindir / "ssh"
    shim.write_text(
        "#!/bin/bash\n"
        "while [ $# -gt 0 ]; do\n"
        '  case "$1" in -l|-o|-i|-p|-F) shift 2;; -*) shift;; *) break;; esac\n'
        "done\n"
        "shift  # the host\n"
        'exec bash -c "$*"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}:{__import__('os').environ['PATH']}")


def test_the_ssh_code_path_syncs_verifies_and_guards_teardown(tree, tmp_path, ssh_shim):
    dest = tmp_path / "out"
    host = [
        "--host",
        "worker@a2-host",
        "--src",
        str(tree),
        "--run-id",
        "r1",
        "--dest",
        str(dest),
    ]
    assert (
        persist.main(
            ["sync", *host, "--stage", "final", "--final", "--margin-gib", "0.001"]
        )
        == 0
    )
    receipt = json.loads(next((dest / "receipts").glob("final-*.json")).read_text())
    assert (
        receipt["host"] == "worker@a2-host" and receipt["verified"] and receipt["final"]
    )
    assert (dest / "data" / "logs" / "server.log").exists()
    assert persist.main(["verify-final", *host]) == 0
    (tree / "logs" / "server.log").write_text(
        "changed on the host after the final copy"
    )
    assert persist.main(["verify-final", *host]) == 6
