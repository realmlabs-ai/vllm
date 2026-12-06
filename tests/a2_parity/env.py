# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment fingerprint and artifact hashing for the A2 parity suite."""

from __future__ import annotations

import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
import sys
from pathlib import Path

_PKGS = (
    "torch",
    "transformers",
    "tokenizers",
    "triton",
    "flashinfer-python",
    "xgrammar",
    "huggingface-hub",
    "numpy",
    "vllm",
)


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return ""


def freeze_hash() -> tuple[str, int]:
    """sha256 of the sorted ``name==version`` set of installed distributions."""
    lines = sorted(
        f"{d.metadata['Name'].lower()}=={d.version}"
        for d in md.distributions()
        if d.metadata["Name"]
    )
    return sha256_bytes("\n".join(lines).encode()), len(lines)


def _gpus() -> list[dict]:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except Exception:
        return []
    return [
        dict(zip(("name", "driver", "memory"), (x.strip() for x in line.split(","))))
        for line in out.splitlines()
        if line.strip()
    ]


def model_identity(snapshot_dir: str | Path) -> dict:
    """Identity of a cached HF snapshot: revision dir name plus sha256 of each file."""
    snap = Path(snapshot_dir).resolve()
    files = {
        p.name: sha256_file(p)
        for p in sorted(snap.iterdir())
        if p.is_file()
        and (p.suffix in {".safetensors", ".json"} or p.name == "tokenizer.model")
    }
    return {"snapshot": snap.name, "files": files}


def fingerprint(
    repo: str | Path | None = None, extra_files: dict[str, str] | None = None
) -> dict:
    repo = Path(repo) if repo else Path(__file__).resolve().parents[2]
    pk = {}
    for name in _PKGS:
        try:
            pk[name] = md.version(name)
        except md.PackageNotFoundError:
            pk[name] = None
    fh, n = freeze_hash()
    fp = {
        "git_head": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain", "--untracked-files=no")),
        "git_base_ancestor_of_head": None,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": pk,
        "freeze_sha256": fh,
        "freeze_count": n,
        "gpus": _gpus(),
        "input_files": {k: sha256_file(v) for k, v in (extra_files or {}).items()},
    }
    try:
        import torch

        fp["torch_cuda"] = torch.version.cuda
        fp["cuda_available"] = torch.cuda.is_available()
    except Exception:
        pass
    return fp


def write_artifact(artifact_dir: str | Path, name: str, payload: dict) -> str:
    """Write ``payload`` as canonical JSON and return its sha256."""
    d = Path(artifact_dir)
    d.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(payload, indent=2, sort_keys=True).encode()
    (d / name).write_bytes(blob)
    return sha256_bytes(blob)
