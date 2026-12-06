#!/usr/bin/env bash
# A2 engine-level suite, from a clean checkout of the test branch.
# Usage: run_a2.sh <cand_venv> <fork_venv> <qwen_snapshot> <llama_snapshot> <steer_v2.json> \
#                  <probes_dir> <artifact_dir> [extra pytest args]
# <fork_venv> is the rebuilt R-fork (mls_research docs/vllm/setup.md); both venvs on this host.
# Every path is an argument: nothing is read from $HOME, nothing is downloaded (HF_HUB_OFFLINE=1).
set -euo pipefail
CAND=$1 FORK=$2 QWEN=$3 LLAMA=$4 RANK=$5 PROBES=$6 ART=$7
shift 7
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$ART"
export HF_HUB_OFFLINE=1
# The run must execute the frozen candidate: HEAD is the candidate SHA and tracked files are clean (the
# harness is overlaid as untracked files; see STAGING.md). A2_ALLOW_ANY_HEAD=1 is for CPU self-checks only.
CANDIDATE=${A2_CANDIDATE_SHA:-0c0162f9546ec5b8834570153ba274d9ca1cc9d4}
if [ "${A2_ALLOW_ANY_HEAD:-0}" != 1 ]; then
  [ "$(git rev-parse HEAD)" = "$CANDIDATE" ] || { echo "HEAD is not the candidate $CANDIDATE" >&2; exit 2; }
  [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "tracked files are modified" >&2; exit 2; }
fi
"$CAND/bin/python" -P -c "import vllm; print('vllm resolves to', vllm.__file__)"
# GPU budget (Piotr: 16-24 busy GPU-hours over 3-4 working days): the ledger lives with the artifacts and survives
# restarts. Stop here if it is spent, and refuse to start unless the GPU is idle (no compute process, memory
# <= A2_IDLE_MEM_MIB; utilization is not part of the check).
export A2_BUDGET_FILE="${A2_BUDGET_FILE:-$ART/budget.jsonl}"
BUDGET="$CAND/bin/python -P $PWD/tests/a2_parity/budget.py"
$BUDGET status
$BUDGET check || { echo "A2 budget is spent: not starting" >&2; exit 4; }
$BUDGET idle || { echo "GPU is not idle: not starting" >&2; exit 5; }
# C20: native libraries, from a neutral cwd
(cd /tmp && "$CAND/bin/python" -P -s "$OLDPWD/tests/a2_parity/native_libs.py" "$ART/c20_cand.json")
rc=0
"$CAND/bin/python" -m pytest -p no:cacheprovider -o addopts="" tests/a2_parity -v \
  --a2-artifact-dir "$ART" --a2-model-snapshot "$QWEN" --a2-llama-snapshot "$LLAMA" \
  --a2-ranking "$RANK" --a2-probes-dir "$PROBES" \
  --a2-candidate-python "$CAND/bin/python" --a2-reference-python "$FORK/bin/python" "$@" || rc=$?
$BUDGET status
# A skipped S7 (dev_check needs --a2-mls-url/--a2-child-url) is not a pass: report it and fail the run.
"$CAND/bin/python" -P - "$ART/a2_run.json" <<'PY' || rc=3
import json, sys
rows = json.load(open(sys.argv[1]))["cases"]
if "S7" not in rows:
    print("S7 (dev_check against a live MLS) was not run: steering sign-off is incomplete", file=sys.stderr)
    sys.exit(1)
PY
exit $rc
