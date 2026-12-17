# About this fork (`realmlabs-ai/vllm`)

**Who this is for.** Anyone who lands on this repository and wonders why it differs from [vLLM](https://github.com/vllm-project/vllm): users of the fork, contributors, and people comparing it with its parent forks. It assumes you know what vLLM is.

**What this repository is.** It is vLLM plus code that reads and steers a model's internal activations while the model serves requests. The sections below say where that code came from, who added what, and which branch is which.

*State described here: 2026-12-17. Branch heads quoted are the heads before this file was added.*

## 1. Lineage: three repositories

| step | repository | role |
| --- | --- | --- |
| 1 | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) | The canonical project, called **upstream** below. |
| 2 | [`RhizoNymph/vllm`](https://github.com/RhizoNymph/vllm) | A GitHub fork of upstream, created 2026-03-21. Its author (GitHub user RhizoNymph, who also commits as "Nymph") wrote the activation-capture and vector-steering features. |
| 3 | [`realmlabs-ai/vllm`](https://github.com/realmlabs-ai/vllm) (this repository) | A GitHub fork of RhizoNymph's fork, created 2026-06-30. The GitHub API reports `parent` = `RhizoNymph/vllm` and `source` = `vllm-project/vllm`. |

The fork badge on GitHub only says which repository a fork was created from. The attribution below comes from the commit history (ancestry, per-path commit authors and file-content comparisons), checked on 2026-12-17.

## 2. What RhizoNymph's fork adds to upstream

These capabilities were already in the code when Realm took it over, at commit [`a4c8cfc1`](https://github.com/realmlabs-ai/vllm/commit/a4c8cfc13e2d44a3c42310e83556d89895dd50d6) (a merge in RhizoNymph's repository, dated 2026-06-29, which the old line's history contains). Of the 48 commits in the old line's history that touch `vllm/v1/capture/`, RhizoNymph wrote 44 and Realm authors wrote 4.

| capability | what it does | where it lives |
| --- | --- | --- |
| **Activation capture and consumers** | Reads hidden states from chosen layers and positions inside the forward pass, per request, and hands them to plug-in *consumers* (for example one that writes them to disk durably). Capture points include `pre_attn`, `post_attn`, `post_block`, `mlp_in` and `mlp_out`. | `vllm/v1/capture/` (plug-in registry, admission control, a per-step gate, an activation store, the driver bridge) |
| **Vector steering** | Adds precomputed vectors to the residual stream of decoder layers. Opt-in through `--enable-steering`. | `vllm/config/steering.py`, `docs/features/steering.md` |
| **A Rust server frontend and serving additions** | Extra server pieces. | `rust/src/server/`, `vllm/entrypoints/serve/` |
| **Docs and examples** | Capture-consumer guide, design notes, example plug-ins. | `docs/features/`, `docs/design/`, `examples/capture_consumers/` |

RhizoNymph's own description of these features is the "About This Fork" section of the README on `feat/integration` (commit [`9c92c0ea`](https://github.com/realmlabs-ai/vllm/commit/9c92c0eac9), 2026-06-26); this file does not repeat it.

Two caveats. First, the counts are commit counts per path, not lines of code. Second, authorship was not classified for every file of the fork's delta, only for the rows above.

**RhizoNymph's current branches were not compared.** His repository has kept moving since the shared point: GitHub's compare shows his `feat/integration` 9,946 commits ahead of ours and 11 behind (the 9,946 was not broken down, but it includes upstream he has merged since). Whatever he has built since 2026-06-29 is outside this document.

## 3. What Realm adds

Eleven commits on the old line were written after the shared point `a4c8cfc1`, by Realm authors. They change 28 files (+1,269/−22):

| addition | commits | what it is |
| --- | --- | --- |
| **Neuron steering** | [`0b6259cf`](https://github.com/realmlabs-ai/vllm/commit/0b6259cf063170ba31b8edba6383453f03b23be7), [`f90705fc`](https://github.com/realmlabs-ai/vllm/commit/f90705fc97950ad0d35f161128d4f528a5ce006f), [`123983c4`](https://github.com/realmlabs-ai/vllm/commit/123983c4b022939932820cb2c0a389f70846938b) (Piotr Mardziel) | Per-request steering of chosen neurons in the MLP (the feed-forward block of a transformer layer) from a fixed ranking file, first for Qwen3.5. A request names a mode (reflect or amplify), a number of top neurons, a quantile and a strength. Files: `vllm/config/neuron_steering.py`, `vllm/model_executor/layers/neuron_steering.py`. |
| **Capture layer mix** | [`7f0c5f4d`](https://github.com/realmlabs-ai/vllm/commit/7f0c5f4d96803551ab5f679f6a98db9acf702fee), [`44c50b6f`](https://github.com/realmlabs-ai/vllm/commit/44c50b6f6252131bd8b8d5ed4a2677e7fabe11ec) (Piotr Mardziel) | A capture mode that returns a weighted layer-norm sum of several layers' residuals, accumulated on the GPU, with group members so that a block vLLM never materializes can be rebuilt from two existing taps (`post_attn` and `mlp_out`: RhizoNymph's code already fired both, and this change let the bundled filesystem consumer accept `mlp_out`). |
| **A `post_norm` capture hook; a prefix-store fix** | [`bd91e4a7`](https://github.com/realmlabs-ai/vllm/commit/bd91e4a7cee42dea30d75ae38c01584141b9bd0f) (Kasra Ahmadi) | Adds one more capture point and fixes how captures are served when the prompt prefix is already stored. |
| **Adaptive draining of late capture results** | [`62759ef8`](https://github.com/realmlabs-ai/vllm/commit/62759ef8031aa36807a1bba92c0b6e268b20a6ce) (Kasra Ahmadi) | Collects capture results that finish after their request, adaptively, instead of on a fixed once-per-second tick. |

The remaining four commits are three merge commits for the pull requests that brought these in and one formatting commit (`6d2fc95a`). "Realm adds" here means "absent at `a4c8cfc1` and added by these commits". It does not mean nobody else has built something similar: whether RhizoNymph has parallel implementations was not checked.

## 4. The re-port onto upstream `88e21037`

The old line carried its changes on top of upstream `d0a100c87af8` (2026-05-24). The new line carries them on top of upstream [`88e210375ec5`](https://github.com/vllm-project/vllm/commit/88e210375ec5d9ec15e8f73c6b9d51ac8fa4a728) (2026-12-10).

Git history alone is misleading about the old base. The merge-base of the old head with upstream is the May 24 commit, but on 2026-06-22 RhizoNymph imported upstream with a single squashed commit ([`e0ca868e`](https://github.com/realmlabs-ai/vllm/commit/e0ca868e27e2d1df872ce6773814b197ef877ba7), one parent, 2,010 files). Comparing file contents instead: of the 1,145 files under `vllm/` and `csrc/` that changed upstream between May 24 and `a331589394` (2026-06-18), 1,062 match the June 18 version in the old head and none match the May 24 version. The old line therefore had upstream content from about June 18 or later, while its ancestry shows May 24.

The new line is a **re-port**, not a merge of the old history: [`4760baf3`](https://github.com/realmlabs-ai/vllm/commit/4760baf306cf653ef624c9b25ea59856076ce12d) is not an ancestor of [`f58915ef`](https://github.com/realmlabs-ai/vllm/commit/f58915ef4d51c7b3ea79696761dbf134458eb6a4). The range `88e21037..f58915ef` has 5 commits, all authored by Piotr Mardziel: the port, plus the merge commits of pull requests [#6](https://github.com/realmlabs-ai/vllm/pull/6) and [#7](https://github.com/realmlabs-ai/vllm/pull/7). **Those five authors do not describe where the code came from.** The ported capture, steering and layer-mix code originates in the work described in sections 2 and 3, by content continuity (the port started from the old line's changes); a per-file comparison was not done. Its original authorship is visible only in the old range, which stays reachable at `4760baf3` on `feat/integration`.

Pull request #7 is a fix found while testing: upstream's engine warm-up sends synthetic requests through the model before graph capture, which started a consumer's GPU thread while a CUDA graph was being captured. The fix keeps those warm-up requests away from capture and makes capture planning and dispatch refuse to run during graph capture.

Ported, in the sense that each name appears in the current line's code: capture and consumers, the `post_attn`, `mlp_out` and `post_norm` capture points, layer mix, neuron steering and the late-result drain. Not ported: vector steering (`--enable-steering`), packed or sharded capture layouts, and the capture-consumer docs and examples, which remain on the old line.

## 5. Which branch is which

| branch | head | what it is |
| --- | --- | --- |
| [`feat/integration`](https://github.com/realmlabs-ai/vllm/tree/feat/integration) (GitHub default) | `4760baf3` | The **old line**: upstream May 24 base, RhizoNymph's work, and Realm's 11 commits. |
| [`base/upstream-88e21037`](https://github.com/realmlabs-ai/vllm/tree/base/upstream-88e21037) | `f58915ef` | The **current line**: the re-port on upstream `88e21037`, with fix #7. |
| `base/upstream-77b6d4ea`, `port/*` | | Earlier working branches of the port. Not for use. |

The default branch is what GitHub shows, and it still shows the old line. Whether to make `base/upstream-88e21037` the default is a repository setting that has not been decided. A documentation-only commit after `f58915ef` leaves the code of the current line unchanged.

## 6. Building

Build as upstream documents for installs with precompiled kernels, using upstream's precompiled wheel for the base commit `88e210375ec5` (set `VLLM_USE_PRECOMPILED=1` and point `VLLM_PRECOMPILED_WHEEL_LOCATION` at that wheel, then install this checkout in editable mode). The wheels for that commit ship `_C_stable_libtorch` rather than `vllm._C`, so `import vllm._C_stable_libtorch` is the import check. This file does not list dependency versions; use versions compatible with that upstream commit (its `requirements/` files are the starting point).
