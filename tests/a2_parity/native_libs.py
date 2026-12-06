# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C20: stable-ABI libraries import from a neutral cwd; record sha256 of every .so.

Run with the interpreter under test, from outside the checkout:
``cd /tmp && <python> -P -s <checkout>/tests/a2_parity/native_libs.py <out.json>``.
"""

import importlib
import json
import sys
from pathlib import Path

import vllm

root = Path(vllm.__file__).parent
res = {"imports": {}, "so": {}, "legacy_imports": {}}
for name in ("vllm._C_stable_libtorch", "vllm._moe_C_stable_libtorch"):
    try:
        importlib.import_module(name)
        res["imports"][name] = "ok"
    except Exception as e:  # recorded, not hidden
        res["imports"][name] = f"{type(e).__name__}: {e}"
import hashlib  # noqa: E402

for p in sorted(root.rglob("*.so")):
    res["so"][str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
res["legacy_imports"] = {
    n: n in sys.modules for n in ("vllm._C", "vllm._moe_C")
}  # must be False for the candidate
Path(sys.argv[1]).write_text(json.dumps(res, indent=2, sort_keys=True))
print(json.dumps({k: res[k] for k in ("imports", "legacy_imports")}))
sys.exit(0 if all(v == "ok" for v in res["imports"].values()) else 1)
