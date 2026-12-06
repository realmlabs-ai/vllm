# A2 staging and execution checklist (x86 `training-gpu-1`; aarch64 GH200 differences at the end)

Execute only after the queue's placement-go. Nothing here contacts a host before that. `$H` is the login the queue
issues; `$A2` is a private directory on the host (never a shared venv or tree). Record every output in the artifact
directory; a step that fails stops and is reported, not worked around.

## 0. Pins (from the matrices and A1)

| item | value |
| --- | --- |
| candidate | `0c0162f9546ec5b8834570153ba274d9ca1cc9d4` (`port/a1-upstream-77b6d4ea`, realmlabs-ai/vllm#4) |
| harness | `test/a2-harness-on-0c0162f9` (realmlabs-ai/vllm#5), overlay only |
| R-fork | vllm `4760baf306cf653ef624c9b25ea59856076ce12d`, rebuilt per the matrix page §1 |
| MLS commit, both arms | `61bb0362` (`deploy/dev-preserve-nocache-on-700f96bf` of mls_research) |
| x86_64 wheel | upstream `2a075c1323d046e5867eacef26dedac678458fcb`, `vllm-0.35.0rc1.dev277%2Bg2a075c132-cp38-abi3-manylinux_2_28_x86_64.whl`, sha256 `a1cba80c83b7aa238fee9887e59799f44f8b846f3658fdc461306c5af3ceb6dc`, 213,902,065 bytes |
| aarch64 wheel | same path with `manylinux_2_28_aarch64`, sha256 `a86ac316170573e58e65bd6291a5ae5255d6b72ff4be1da50453af13f19eba60`, 214,649,906 bytes |
| candidate constraints | mls_research#278 `deploy/vllm/child-constraints.vllm-update-candidate.txt`, pins-only sha256 `b71ecb54861cef94170b7d79ba28d0c4f38a1075b9954cc29d298a5cdccfb277` (199 pins, transformers 5.19.0) |
| steering inputs | `steer_v2.json` sha256 `fe8165cb556cdd3e89e64f256f0a0f13d69ded4747bb2bf3ad6d15e9c9594cbb`; `gate_v2.json` sha256 `a8a2ac69b8eca9d4330df4f677150ddcdc6c9d75c03c1049385c99fea49d4cd5` |

## 1. Host preflight (read-only)

`hostname; uname -m; nvidia-smi -L; nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv`
`nvidia-smi --query-compute-apps=pid,name --format=csv` must list nothing. `df -h $A2` needs at least 150 GB free
(weights about 40 GB, three venvs about 30 GB, artifacts). `uv --version`; Python 3.12 via `uv python install 3.12` into `$A2/.uv-python`.
Record the output as the host fingerprint. Stop if a GPU process is present or memory is not idle.

### GPU budget and idle check (enforced by the runner)

Piotr's approval is 16-24 busy GPU-hours over 3-4 working days. `tests/a2_parity/budget.py` enforces the upper bounds; its docstring is the
specification. Set `A2_MAX_BUSY_HOURS` (default 24) and, if the queue wants a fixed end, `A2_DEADLINE_UTC`; otherwise the deadline is the end
(23:59:59 UTC) of the fourth working day (Monday-Friday, no holiday calendar) counted from the first busy interval.
- **Busy interval:** wall time this suite holds the GPU: every `a2_gpu` case and every server it starts (a server sits on GPU memory between
  cases). Overlaps are merged. Utilization is recorded as evidence, not counted.
- **Ledger:** `$A2_BUDGET_FILE` (default `<artifact dir>/budget.jsonl`), append-only, fsynced, with a 30 s heartbeat; it survives restarts, and an
  interval left open by a crash is closed at its last heartbeat. Keep it with the artifacts and never delete it mid-window.
- **Stop:** a case or server will not start once the busy hours or the deadline are spent (exit code 4 from `run_a2.sh`); mid-interval a watchdog
  kills the server's whole process group and records `budget_stop`, and the run ends.
- **Idle predicate:** no compute process on any GPU and memory in use at most `A2_IDLE_MEM_MIB` (default 512). A process-free GPU showing utilization
  (for example 24%) is idle. It is checked before every server start and before any case that starts no server; a refusal ends the run (exit 5).
- **MLS arms and anything else holding the GPU** run as `python -P tests/a2_parity/budget.py hold <name> -- <command ...>`, which checks idle, records the command's lifetime as a busy interval, and kills it when the budget is spent (exit 4).
- Queue commands (stdlib only, no GPU use): `python -P tests/a2_parity/budget.py status|check|idle|report` (`report` lists every busy interval with its duration, per test id, plus the merged total and any `budget_stop`) (`check` exits 4 when spent, `idle` exits 5 when not idle).

## 2. Layout and model staging (cached snapshots only: no credential, no network download)

`$A2/{models,env/cand,env/fork,src/candidate,src/mls_ref,src/mls_cand,art,.uv-cache}`; export `HF_HOME=$A2/models`, `HF_HUB_OFFLINE=1`,
`REALM_ML_DICT_SYNC=0`, `TMPDIR=$A2/.tmp`, `UV_CACHE_DIR=$A2/.uv-cache`.

Source is this worker host's HF cache (`~/.cache/huggingface/hub`). Copy each snapshot with symlinks resolved, then hash both sides:

| repo | revision | size |
| --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 19 GB |
| `meta-llama/Llama-3.1-8B-Instruct` (matrix: `Meta-Llama-3.1-8B-Instruct`) | `0e9e39f249a16976918f6564b8830bc894c89659` | 15 GB |
| `realmlabs-ai/Qwen3.5-9B-Base-SAE` | `b4f1062446d75dbde0c0178c1aecf9fb4122d313` | 21 MB |
| `realmlabs-ai/Meta-Llama-3.1-8B` | `f56ec677a20697ae190c93a2c6acc2fc845d4676` | 43 MB |
| `realmlabs-ai/Qwen3.5-9B` (lens `jlens/`) | the snapshot present in the cache (record it) | 3.0 GB |
| `realmlabs-ai/MLS_Probes` | `446de7460f15ead5052aa0872d1d3b451656709f` | 4.1 MB |
| `realmlabs-ai/MLS_PII` | `b9782d94d8a36e52444ab3f6a2fb23e3f3c90a43` | 2.5 MB |

```bash
# on this host: per-file sha256 manifest of the source snapshot, then copy and compare
(cd <snapshot dir> && find -L . -type f -print0 | sort -z | xargs -0 sha256sum) > art/models-<repo>.src.sha256
rsync -aL --partial <snapshot dir>/ "$H":$A2/models/hub/models--<org>--<name>/snapshots/<rev>/
ssh "$H" "cd $A2/models/hub/models--<org>--<name>/snapshots/<rev> && find -L . -type f -print0 | sort -z | xargs -0 sha256sum" > art/models-<repo>.dst.sha256
diff art/models-<repo>.src.sha256 art/models-<repo>.dst.sha256
```
Also write `refs/main` with the revision. A model missing in the source cache stops the run before any credential use. Steering inputs: copy
`steer_v2.json`/`gate_v2.json` from the steering owner's `artifacts/` directory (hashes above) to `$A2/art/inputs/` and verify.

## 3. Source: the frozen candidate, with the harness overlaid untracked

```bash
git clone git@github.com:realmlabs-ai/vllm.git $A2/src/candidate && cd $A2/src/candidate
git checkout --detach 0c0162f9546ec5b8834570153ba274d9ca1cc9d4
git fetch origin test/a2-harness-on-0c0162f9 && git archive FETCH_HEAD tests/a2_parity | tar -x   # untracked overlay
git rev-parse HEAD                                 # must print the candidate SHA
git status --porcelain --untracked-files=no        # must print nothing (dirty: false for vllm_source_identity)
```
`run_a2.sh` refuses to start unless both hold. Running from the harness branch checkout would make `vllm` resolve to a tree whose HEAD
is not the candidate, so provenance would be wrong.

## 4. Candidate environment (private venv)

```bash
uv venv --python 3.12 --managed-python $A2/env/cand
VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_LOCATION="<x86_64 wheel URL above>" \
  uv pip install --python $A2/env/cand/bin/python -c <constraints file> -e $A2/src/candidate
uv pip install --python $A2/env/cand/bin/python -c <constraints file> pytest pytest-asyncio pytest-timeout tblib
```
If the host cannot reach `wheels.vllm.ai`, copy the wheel from a host that can and verify its sha256 first; set the location to the local file.
Verify: wheel sha256 and byte count; `uv pip freeze` hash recorded (compare package set to the 199 pins plus test packages);
C20: `cd /tmp && $A2/env/cand/bin/python -P -s $A2/src/candidate/tests/a2_parity/native_libs.py $A2/art/c20_cand.json` (both libraries import, no legacy `vllm._C`).
Editable installs from source need `setuptools_rust` only with `--no-build-isolation`; do not pass that flag.

## 5. R-fork environment and MLS arms

Rebuild R-fork exactly as the matrix page §1 recipe (private checkout, `git checkout 61bb0362`, submodule at `4760baf306cf`, `child-constraints.txt`
from that commit). Accept it when its freeze diffs to zero against `deploy/vllm/child-constraints.txt` and the same `.so` set imports from a neutral
cwd. If the wheel route fails, stop and tell `piotrm-mls` (a source build is a scope change). Both MLS arms use commit `61bb0362`; each arm's
child comes from `VLLM_CHILD_PYTHON`. Production child and service settings (read from the running GH200 prod process by `piotrm-mls`; same on both arms):

| group | settings |
| --- | --- |
| limits | `VLLM_CHILD_MAX_MODEL_LEN=16384`, `VLLM_CHILD_MAX_MODEL_LENS=262144,131072` (Qwen, Llama), `VLLM_CHILD_MAX_NUM_SEQS=64`, `VLLM_CHILD_EXIT_ON_DEATH=1`, `VLLM_CHILD_GPUS=0,0` (one child per model on GPU 0) |
| capture | `VLLM_CHILD_GRAPHSAFE_KEYS=17:pre_attn,20:pre_attn,21:pre_attn`, `VLLM_CHILD_FINAL_BLOCK_CAPTURE` on, `VLLM_CHILD_PII_CAPTURE=1`, `VLLM_CHILD_ACTIVATION_CACHE_GB=2`, `VLLM_CHILD_ENABLE_PREFIX_CACHING` on |
| memory | prod `VLLM_CHILD_GPU_MEM_UTILS=0.33,0.36` on a 94.5 GiB GPU: on an 80 GiB A100 keep the same absolute GiB per child, record the values used, same on both arms |
| allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in the parent. If an A100 reports a false OOM with it, drop it on **both** arms and record that |
| signals and heads | `LLM_SERVICE_SIGNAL_WHITELIST=qwen3_5_9b_base_l16_64k_topk50,qwen3_5_9b_l19_65k_jumprelu,l20_res_8x`; `LLM_SERVICE_PROBES_REVISION=446de7460f15ead5052aa0872d1d3b451656709f` and `LLM_SERVICE_PROBES_MANIFEST` pointing at the same copy on both arms: the file is untracked and hand-deployed on the GH200s, so take it from the lore asset `team/goals/vllm-updates/a2-capture-mls-matrix.assets/probes-manifest.json` and verify sha256 `59697ed5f8f078127e777219413206a944d33cdc06687bdf6fa0c10c96a8af58`; `LLM_SERVICE_PII_REPO=realmlabs-ai/MLS_PII`, `LLM_SERVICE_PII_SCOPE=turn_aggregation`; `LLM_SERVICE_PROMPT_SIGNALS=none`; `LLM_SERVICE_LENS_HEAD_DTYPE=bfloat16`; `LLM_SERVICE_LOAD_LENSES=true`; `LLM_SERVICE_SAE_TOPICS_REVISION=qwen3_5_9b_l19_65k_jumprelu=996c9059decb232620338be03e3b524799798eff` |
| isolation | `REALM_ML_DICT_SYNC=0`, `HF_HUB_OFFLINE=1` on both arms |
| per arm, distinct | `LLM_SERVICE_SAE_STREAM_ADDR`, `LLM_SERVICE_LENS_STREAM_ADDR`, `VLLM_CHILD_CAPTURE_ROOT`, and the ports (chosen at launch, recorded) when the arms run side by side |
| steering rows | `LLM_SERVICE_NEURON_STEERING_RANKING` and `_GATE` pointing at the staged `steer_v2.json` / `gate_v2.json` (hashes in section 0) |

## 6. Run order (matrix §6) and the stop rule

1. Fingerprint both environments (`env.fingerprint`, freeze hashes, `.so` hashes). 2. C20, then C1-C4 (C3 sweeps concurrency 1, 2, 3, 5, 8, 17, 33, 64 with `max_num_seqs` 64). 3. C5-C8, then C9-C13. 4. C14-C17, then C18
(`pristine_regression.py` with a pristine `77b6d4ea` checkout and its own venv). 5. Steering S1-S7: S1-S6 with `run_a2.sh -k steering or gate`, in both
`--a2-batch-invariant` and default mode, piecewise and FULL; S7 `dev_check.py` against a live MLS (`run_a2.sh` fails if S7 did not run). 6. Fingerprint both environments again and compare. Persist after every stage (section 7).

An `a2_stop` row failing (C3, C7, C12, C17) ends the run and goes to the owner. Any other bound exceeded: finish the stage, then send the numbers to the
owner; nothing is auto-accepted. A base divergence in S2 stops the steered rows and goes to `piotrm-mls-steering` with the first divergence index.

## 7. Off-host persistence and teardown (the host's NVMe is ephemeral)

Everything under `$A2/art` (a2_run.json, c20_*.json, server logs, the model hash manifests, freeze files, `budget.jsonl`) must reach the worker's
durable directory before the host is torn down. The coordinator runs `tests/a2_parity/persist.py` **from the worker**, never on the host
(rsync/ssh in; stdlib only). Run id `<id>` is chosen once per host window, e.g. `x86-gpu1-20261206`; results land in
`/home/akash/piotrm-summon-implementation/work/A2-results/x86/<id>/` (`data/`, `receipts/`, `bulk-manifest.<stage>.txt`, `FINAL_OK.json`).

```bash
cd /home/akash/piotrm-summon-implementation/work/vllm   # the harness checkout (test branch)
# after EACH run stage (preflight, C20, C1-C4, C5-C8, C9-C13, C14-C17, C18, S1-S7):
python -P tests/a2_parity/persist.py sync --host "$H" --src "$A2/art" --run-id <id> --stage <stage-name>
# last copy, with servers stopped and the budget ledger closed:
python -P tests/a2_parity/persist.py sync --host "$H" --src "$A2/art" --run-id <id> --stage final --final
# REQUIRED immediately before teardown: exit 0 only if the host's artifacts, FINAL_OK.json and the local copy still agree
python -P tests/a2_parity/persist.py verify-final --host "$H" --src "$A2/art" --run-id <id>
```
Each `sync` does: preflight (source size of the transfer set from an rsync dry run, plus a margin, `--margin-gib` default 5, against free space at the
destination) -> `rsync -a --partial --partial-dir=.rsync-partial` (resumable: rerun the same command after an interruption) -> sha256 manifest of every
source file and every copied file -> exact comparison -> a receipt in `receipts/<stage>-<utc>.json` (files, source bytes, free space, manifest sha256,
verified, the command line). It exits 6 on a short disk, an rsync error, or any missing, extra or differing file. Pass `--ssh-opts "-i <key>"` (or set
`A2_SSH_OPTS`) for the host key. **Teardown is refused unless `verify-final` has exited 0 within the same session**; it also exits 6 when the host changed
after the final copy.

Bulk raw captures (`a2-cap-*`, `a2-gate-*` roots under `$A2/art`) can be tens of GB, so by default they are not copied: their per-file sha256 and sizes are
(`bulk-manifest.<stage>.txt`), which is what the receipts and the owners' comparisons need. Add `--include-bulk` to copy them too (the preflight then sizes them).
Syncing while servers still write files can fail the hash comparison; rerun once they are idle.

Then record a manifest in checklist item #5 with exact commands. At the end: stop servers, delete `$A2/env`, `$A2/src` and the staged weights this run created
(record what was deleted and where), and report the host as idle. No A3 canary, restart, merge or live change.

## 8. aarch64 GH200 differences

Use the aarch64 wheel and an aarch64-resolved constraint set (the x86 pins are the starting point; record every difference). Rebuild R-fork on the same
GH200. Rows: C1 (layers 16, 17, 31), C3 at concurrency 8, C9 short and mid, C14 probes and SAEs, C20, and the same bounds as x86. Terminate the instance
after the smoke and record the termination; delete the dedicated SSH key pair.
