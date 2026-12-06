# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Off-host persistence of A2 artifacts: pull, verify by full hash manifest, and gate teardown.

The A2 host's NVMe is ephemeral, so everything under ``$A2/art`` must reach this worker's durable work
directory before the host goes away. The coordinator runs this from the worker, never from the host:

    python -P tests/a2_parity/persist.py sync --host $H --src $A2/art --run-id <id> --stage <stage>
    python -P tests/a2_parity/persist.py sync --host $H --src $A2/art --run-id <id> --stage final --final
    python -P tests/a2_parity/persist.py verify-final --host $H --src $A2/art --run-id <id>   # exit 0 required before teardown

``sync`` does: preflight free space (source size of the transfer set plus a margin) -> rsync with
partial-resume -> full sha256 manifest of source and destination -> compare -> receipt. It exits
non-zero on any mismatch or when space is short. ``--final`` additionally writes ``FINAL_OK.json``.
``verify-final`` re-hashes the source now and compares it with ``FINAL_OK.json`` and the local copy,
so teardown is refused if anything changed or the copy is not intact.

Bulk capture roots (``a2-cap-*``, ``a2-gate-*``: raw activation ``.bin`` files, possibly tens of GB)
are not copied by default; their per-file sha256 manifest and sizes are (``bulk-manifest.<stage>.txt``).
``--include-bulk`` copies them too. ``--host ''`` treats ``--src`` as a local path (used by the CPU tests).
"""

from __future__ import annotations

import argparse
import datetime as dt
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_ROOT = Path("/home/akash/piotrm-summon-implementation/work/A2-results/x86")
BULK = ("a2-cap-*", "a2-gate-*")
UTC = dt.UTC


def is_bulk(path: str) -> bool:
    """True when a directory component of ``path`` (at any depth) names a bulk capture root;
    the same rule as rsync's unanchored ``--exclude``."""
    return any(fnmatch.fnmatch(d, b) for d in Path(path).parts[:-1] for b in BULK)


class PersistError(RuntimeError):
    pass


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _ssh(host: str, ssh_opts: str, remote_cmd: str) -> list[str]:
    return ["ssh", *shlex.split(ssh_opts), host, remote_cmd]


def _excludes(include_bulk: bool) -> list[str]:
    return [] if include_bulk else [f"--exclude={b}/" for b in BULK]


def _source(host: str, src: str) -> str:
    return f"{host}:{src.rstrip('/')}/" if host else f"{src.rstrip('/')}/"


def source_bytes(
    host: str, src: str, ssh_opts: str, include_bulk: bool, into: Path
) -> int:
    """Size of the transfer set, from rsync's own dry run (so excludes are applied identically)."""
    cmd = [
        "rsync",
        "-an",
        "--stats",
        "-e",
        f"ssh {ssh_opts}",
        *_excludes(include_bulk),
        _source(host, src),
        f"{into}/",
    ]
    out = _run(cmd)
    m = re.search(r"Total file size: ([\d,]+) bytes", out.stdout)
    if out.returncode != 0 or not m:
        raise PersistError(f"cannot size the source: {out.stderr.strip()[-300:]}")
    return int(m.group(1).replace(",", ""))


def preflight(dest: Path, need: int, margin_gib: float) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest).free
    margin = int(margin_gib * 1024**3)
    info = {"source_bytes": need, "free_bytes": free, "margin_bytes": margin}
    if free < need + margin:
        raise PersistError(
            f"not enough space at {dest}: need {need} + margin {margin}, free {free}"
        )
    return info


def rsync(
    host: str, src: str, data: Path, ssh_opts: str, include_bulk: bool
) -> subprocess.CompletedProcess:
    data.mkdir(parents=True, exist_ok=True)
    cmd = [
        "rsync",
        "-a",
        "--partial",
        "--partial-dir=.rsync-partial",
        "--info=stats2",
        "-e",
        f"ssh {ssh_opts}",
        *_excludes(include_bulk),
        _source(host, src),
        f"{data}/",
    ]
    return _run(cmd)


def _parse_manifest(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if line.strip():
            digest, _, path = line.partition("  ")
            out[path.removeprefix("./")] = digest
    return out


def source_manifest(
    host: str, src: str, ssh_opts: str, include_bulk: bool, bulk_only: bool = False
) -> dict[str, str]:
    """sha256 of every file of the transfer set (or, with ``bulk_only``, of the bulk roots) on the source."""
    if bulk_only:
        pred = " -o ".join(f"-path '*/{b}/*'" for b in BULK)
        find = f"find . -type f \\( {pred} \\) -print0"
    elif include_bulk:
        find = "find . -type f -print0"
    else:
        pred = " ".join(f"! -path '*/{b}/*'" for b in BULK)
        find = f"find . -type f {pred} -print0"
    inner = (
        f"cd {shlex.quote(src)} && {find} | LC_ALL=C sort -z | xargs -0 -r sha256sum"
    )
    out = _run(_ssh(host, ssh_opts, inner)) if host else _run(["bash", "-c", inner])
    if out.returncode != 0:
        raise PersistError(f"source manifest failed: {out.stderr.strip()[-300:]}")
    return _parse_manifest(out.stdout)


def local_manifest(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".rsync-partial" not in p.parts:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while block := f.read(1 << 24):
                    h.update(block)
            out[str(p.relative_to(root))] = h.hexdigest()
    return out


def manifest_digest(m: dict[str, str]) -> str:
    return hashlib.sha256(
        "".join(f"{h}  {p}\n" for p, h in sorted(m.items())).encode()
    ).hexdigest()


def diff(a: dict[str, str], b: dict[str, str]) -> dict[str, list[str]]:
    return {
        "missing_in_copy": sorted(a.keys() - b.keys()),
        "extra_in_copy": sorted(b.keys() - a.keys()),
        "hash_differs": sorted(k for k in a.keys() & b.keys() if a[k] != b[k]),
    }


def _now() -> str:
    return dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def sync(a: argparse.Namespace) -> dict:
    dest = Path(a.dest) if a.dest else DEFAULT_ROOT / a.run_id
    data = dest / "data"
    data.mkdir(parents=True, exist_ok=True)
    need = source_bytes(a.host, a.src, a.ssh_opts, a.include_bulk, data)
    pre = preflight(dest, need, a.margin_gib)
    rs = rsync(a.host, a.src, data, a.ssh_opts, a.include_bulk)
    if rs.returncode != 0:
        raise PersistError(
            f"rsync failed (rc={rs.returncode}): {rs.stderr.strip()[-300:]}"
        )
    src_m = source_manifest(a.host, a.src, a.ssh_opts, a.include_bulk)
    cpy_m = local_manifest(data)
    if not a.include_bulk:
        bulk = source_manifest(a.host, a.src, a.ssh_opts, True, bulk_only=True)
        (dest / f"bulk-manifest.{a.stage}.txt").write_text(
            "".join(f"{h}  {p}\n" for p, h in sorted(bulk.items()))
        )
        cpy_m = {k: v for k, v in cpy_m.items() if not is_bulk(k)}
    d = diff(src_m, cpy_m)
    ok = not any(d.values())
    receipt = {
        "run_id": a.run_id, "stage": a.stage, "final": bool(a.final), "host": a.host, "src": a.src, "dest": str(dest),
        "when": _now(), "include_bulk": a.include_bulk, "preflight": pre, "rsync_rc": rs.returncode,
        "files": len(src_m), "manifest_sha256": manifest_digest(src_m), "verified": ok, "diff": d,
        "command": " ".join(sys.argv),
    }  # fmt: skip
    (dest / "receipts").mkdir(exist_ok=True)
    (dest / "receipts" / f"{a.stage}-{receipt['when']}.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True)
    )
    if not ok:
        raise PersistError(f"copy does not match the source: {json.dumps(d)[:600]}")
    if a.final:
        (dest / "FINAL_OK.json").write_text(json.dumps({"manifest_sha256": receipt["manifest_sha256"], "when": receipt["when"], "files": len(src_m),
                                                       "include_bulk": a.include_bulk}, indent=2))  # fmt: skip
    return receipt


def verify_final(a: argparse.Namespace) -> dict:
    """Teardown guard: the source, FINAL_OK.json and the local copy must all agree right now."""
    dest = Path(a.dest) if a.dest else DEFAULT_ROOT / a.run_id
    marker = dest / "FINAL_OK.json"
    if not marker.exists():
        raise PersistError(f"no final copy yet: {marker} is missing")
    final = json.loads(marker.read_text())
    src_m = source_manifest(a.host, a.src, a.ssh_opts, final["include_bulk"])
    cpy_m = local_manifest(dest / "data")
    if not final["include_bulk"]:
        cpy_m = {k: v for k, v in cpy_m.items() if not is_bulk(k)}
    d = diff(src_m, cpy_m)
    cur = manifest_digest(src_m)
    ok = cur == final["manifest_sha256"] and not any(d.values())
    out = {
        "ok": ok,
        "source_manifest_sha256": cur,
        "final_manifest_sha256": final["manifest_sha256"],
        "diff": d,
    }
    if not ok:
        raise PersistError(f"final copy is stale or damaged: {json.dumps(out)[:600]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "verify-final"):
        p = sub.add_parser(name)
        p.add_argument(
            "--host",
            required=True,
            help="user@host of the A2 host ('' = local path, for tests)",
        )
        p.add_argument("--src", required=True, help="remote artifact dir, i.e. $A2/art")
        p.add_argument("--run-id", required=True)
        p.add_argument("--dest", help=f"default: {DEFAULT_ROOT}/<run-id>")
        p.add_argument("--ssh-opts", default=os.environ.get("A2_SSH_OPTS", ""))
        p.add_argument("--include-bulk", action="store_true")
    s = sub.choices["sync"]
    s.add_argument("--stage", required=True)
    s.add_argument("--final", action="store_true")
    s.add_argument("--margin-gib", type=float, default=5.0)
    a = ap.parse_args(argv)
    try:
        out = sync(a) if a.cmd == "sync" else verify_final(a)
    except PersistError as e:
        print(f"PERSIST FAILED: {e}", file=sys.stderr)
        return 6
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
