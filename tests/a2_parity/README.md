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

## Notes for the owners

- Graph-safe keys default to the six prod keys (matrix page, C2); override with `--a2-graphsafe-keys`.
- C1 compares `pre_attn@L` with HF `hidden_states[L]`, `post_block@L` with `hidden_states[L+1]` and `post_norm`
  with the last hidden state; `post_attn`/`mlp_out` are compared to R-fork only (no MLS HF definition).
- S6 reads `pre_attn` at layer 16 (MLS gate layer 15 plus its +1 offset) with `--capture-graphsafe-key 16:pre_attn`,
  and ties it to `post_block@15` in an eager test.
- S4/S5/S6 run in both batch modes: `--a2-batch-invariant` gates on equality with solo runs; the default mode gates
  on equality with a control batch (steered request replaced by an unsteered copy of its prompt).
- `logparse.py` reads the resolved graph mode, capture sizes and block size from the startup log. Its patterns are
  not yet validated against a GPU log and fail loudly if they find nothing.
- The steering ranking is `steer_v2.json`, sha256 `fe8165cb556cdd3e89e64f256f0a0f13d69ded4747bb2bf3ad6d15e9c9594cbb`;
  the gate file `gate_v2.json` (sha256 `a8a2ac69b8eca9d4330df4f677150ddcdc6c9d75c03c1049385c99fea49d4cd5`) is MLS-side.
