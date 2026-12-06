# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""C18: failing test IDs on the candidate equal those on a pristine base, same host.

``python pristine_regression.py <candidate_python> <candidate_checkout> <pristine_python>
<pristine_checkout> <out.json>``. Runs the A1 check-2 upstream test set in each checkout
and compares the sets of failing/erroring node ids. Each checkout needs its own venv.
"""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

TESTS = [
    "tests/test_sampling_params.py", "tests/v1/test_request.py",
    "tests/v1/core/test_scheduler.py", "tests/v1/core/test_kv_cache_utils.py",
    "tests/v1/engine/test_output_processor.py", "tests/v1/engine/test_engine_args.py",
    "tests/engine/test_arg_utils.py", "tests/config",
    "tests/v1/engine/test_logprobs_processor.py",
    "tests/v1/engine/test_input_processor_executor.py",
]  # fmt: skip


def failing(py: str, repo: str, out: Path) -> set[str]:
    xml = out.with_suffix(".xml")
    subprocess.run(
        [py, "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "-q",
         f"--junitxml={xml}", *TESTS],
        cwd=repo, check=False,
    )  # fmt: skip
    ids = set()
    for tc in ET.parse(xml).getroot().iter("testcase"):
        if tc.find("failure") is not None or tc.find("error") is not None:
            ids.add(f"{tc.get('classname')}::{tc.get('name')}")
    return ids


if __name__ == "__main__":
    cand_py, cand, pri_py, pri, out = sys.argv[1:6]
    out = Path(out)
    a = failing(cand_py, cand, out.with_name("c18_candidate"))
    b = failing(pri_py, pri, out.with_name("c18_pristine"))
    res = {"candidate_failing": len(a), "pristine_failing": len(b),
           "only_candidate": sorted(a - b), "only_pristine": sorted(b - a)}  # fmt: skip
    out.write_text(json.dumps(res, indent=2))
    print({k: (v if isinstance(v, int) else len(v)) for k, v in res.items()})
    sys.exit(0 if not res["only_candidate"] and not res["only_pristine"] else 1)
