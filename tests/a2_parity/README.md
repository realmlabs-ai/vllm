# A2 parity suite (vLLM Route A port)

Retained GPU regression suite for the vllm-updates goal. It validates a candidate build
against the rebuilt current fork (R-fork) and an HF reference, on one host, for the rows
of two binding matrices:

- capture/MLS rows C1-C20: lore `team/goals/vllm-updates/a2-capture-mls-matrix.md` (owner `piotrm-mls`);
- steering rows S1-S7: checklist item #4 of `team/goals/vllm-updates.md` (owner `piotrm-mls-steering`).

`matrix.py` maps each row to its repo. This checkout holds the `vllm` rows (C1-C5, C7, C12, C16, C17,
S1-S7) plus the scripts for C18 and C20; the MLS-side rows (C6, C8-C11, C13-C15) live in `mls_research`
under `tests/component/real_gpu/vllm_a2/`; C19 is these same rows run on the GH200.

## Clean-checkout command

```bash
git clone git@github.com:realmlabs-ai/vllm.git && cd vllm && git checkout <test branch>
tests/a2_parity/run_a2.sh <cand_venv> <fork_venv> <qwen_snapshot> <llama_snapshot> \
    <steer_v2.json> <probes_dir> <artifact_dir> [--a2-batch-invariant] [-k ...]
```

- `cand_venv`: venv with the candidate editable install (precompiled wheel route; constraints from mls_research#278).
- `fork_venv`: private venv with fork `4760baf306cf` rebuilt per the matrix page, same host and GPU type.
- Snapshots are cached HF snapshot directories; `HF_HUB_OFFLINE=1` is set, nothing is downloaded.
- `probes_dir` is mls_research `deploy/probes` (fixture F1). F3 and F5 are generated from it.
- CPU self-checks run anywhere: `pytest tests/a2_parity -o addopts="" -p no:cacheprovider` (GPU cases skip without CUDA).

Other scripts: `native_libs.py` (C20, run from a neutral cwd), `pristine_regression.py` (C18, two checkouts,
two venvs, compares failing test ids).

## Bounds and the stop rule

Bounds are the owners' (see `matrix.py` and `test_capture_gpu.py` constants). Exact-bound rows are marked
`a2_stop`: a failure ends the run for the owner. Any other exceeded bound fails the test with its numbers
in `a2_run.json`; the owner classifies it. Nothing is auto-accepted or relaxed to pass.

Exact cross-batch equality in the steering cases holds only with `VLLM_BATCH_INVARIANT=1`
(`--a2-batch-invariant`); the run records which mode was used. Run both when the owner asks.

## Artifacts

`<artifact_dir>/a2_run.json` (+ `.sha256`): git head and dirty flag, package versions, freeze hash,
GPU names and drivers, sha256 of the steering ranking/gate inputs, model snapshot file hashes, batch-invariant
flag, and per-row results. Server logs are alongside. `c20_cand.json` records every `.so` hash.

## Open items for the owners

- Graph-safe keys (`--a2-graphsafe-keys`, default `17:pre_attn`) must match production: confirm with `piotrm-mls`.
- HF reference exists only for `post_block`/`post_norm` (`hidden_states`); `pre_attn`/`post_attn`/`mlp_out` are
  compared to R-fork only: HF hook definition needed.
- The gate capture hook (`post_block`, layer 15, prompt position -5) must match what MLS reads.
- The steering ranking is expected to be `steer_v2.json` with sha256 `fe8165cb...cbb`; the gate file is
  not used by the engine-level cases (it is MLS-side).
