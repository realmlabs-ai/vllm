# About this fork (`realmlabs-ai/vllm`)

**Who this is for.** Engineers at Realm who build or deploy the MLS service, and anyone who lands on this repository and wonders why it differs from [vLLM](https://github.com/vllm-project/vllm). It assumes you know what vLLM is. It does not assume you know our internal names, so each is explained where it first appears.

**What this repository is.** It is vLLM with extra code that lets the MLS service (Realm's model-serving service, in the private repository `realmlabs-ai/mls_research`) read and steer a model's internal activations while it serves requests. The sections below say where the code came from, what each party added, and which branch to use.

*State described here: 2026-12-17. Branch heads quoted are the heads before this file was added.*

## 1. Lineage: three repositories

| step | repository | role |
| --- | --- | --- |
| 1 | [`vllm-project/vllm`](https://github.com/vllm-project/vllm) | The canonical project. Called **upstream** below. |
| 2 | [`RhizoNymph/vllm`](https://github.com/RhizoNymph/vllm) | A GitHub fork of upstream (created 2026-03-21). Its author (GitHub user RhizoNymph, who also commits as "Nymph") wrote the activation-capture and vector-steering features. |
| 3 | [`realmlabs-ai/vllm`](https://github.com/realmlabs-ai/vllm) (this repository) | A GitHub fork of RhizoNymph's fork (created 2026-06-30). The GitHub API reports `parent` = `RhizoNymph/vllm` and `source` = `vllm-project/vllm`. |

The GitHub fork badge only says which repository a fork was created from. What matters for the code is the commit history, and that was checked separately (section 4).

## 2. What RhizoNymph's fork adds to upstream

These capabilities were already in the code when Realm took it over (at commit [`a4c8cfc1`](https://github.com/realmlabs-ai/vllm/commit/a4c8cfc13e2d44a3c42310e83556d89895dd50d6), a merge in RhizoNymph's repository dated 2026-06-29, which the old line's history contains). Counting the commits in this repository's old history that touch each path, RhizoNymph wrote 44 of the 48 for `vllm/v1/capture/` (Realm authors wrote the other 4).

| capability | what it does | where it lives |
| --- | --- | --- |
| **Activation capture and consumers** | Reads hidden states from chosen layers and positions inside the forward pass, per request, and hands them to plug-in *consumers* (for example one that writes them to disk, durably). | `vllm/v1/capture/` (plug-in registry, admission control, a per-step gate, an activation store, the driver bridge) |
| **Vector steering** | Adds precomputed vectors to the residual stream of decoder layers. Opt-in through `--enable-steering`. | `vllm/config/steering.py`, `docs/features/steering.md` |
| **A Rust server frontend and serving additions** | Extra server pieces. | `rust/src/server/`, `vllm/entrypoints/serve/` |
| **Docs and examples** | Capture-consumer guide, design notes, example plug-ins. | `docs/features/`, `docs/design/`, `examples/capture_consumers/` |

RhizoNymph's own description of these features is the "About This Fork" section of the README on `feat/integration` (commit [`9c92c0ea`](https://github.com/realmlabs-ai/vllm/commit/9c92c0eac9), 2026-06-26); this file does not repeat it.

Two caveats. First, the counts above are commit counts per path in this repository's history, not lines of code. Second, I did not classify authorship for every file of the fork's delta (the fork also carries items that the project's internal planning page lists as not needed by MLS); only the rows above were checked.

**RhizoNymph's current branches were not compared.** His repository has kept moving since the shared point: his `feat/integration` is 9,946 commits ahead of ours and 11 behind (the GitHub compare numbers; I did not break the 9,946 down, but it includes upstream he has merged since). Whatever he has built since 2026-06-29 is outside this document.

## 3. What Realm adds

Eleven commits on the old line were written by Realm authors after the shared point `a4c8cfc1`. They change 28 files (+1,269/−22). This is the verified list:

| addition | commits | what it is for |
| --- | --- | --- |
| **Neuron steering** | [`0b6259cf`](https://github.com/realmlabs-ai/vllm/commit/0b6259cf063170ba31b8edba6383453f03b23be7), [`f90705fc`](https://github.com/realmlabs-ai/vllm/commit/f90705fc97950ad0d35f161128d4f528a5ce006f), [`123983c4`](https://github.com/realmlabs-ai/vllm/commit/123983c4b022939932820cb2c0a389f70846938b) (Piotr Mardziel) | Per-request steering of chosen neurons in the MLP (the feed-forward block of a transformer layer) from a fixed ranking file, first for Qwen3.5. A request names a mode (reflect or amplify), a number of top neurons, a quantile and a strength. Files: `vllm/config/neuron_steering.py`, `vllm/model_executor/layers/neuron_steering.py`. |
| **Layer mix** | [`7f0c5f4d`](https://github.com/realmlabs-ai/vllm/commit/7f0c5f4d96803551ab5f679f6a98db9acf702fee), [`44c50b6f`](https://github.com/realmlabs-ai/vllm/commit/44c50b6f6252131bd8b8d5ed4a2677e7fabe11ec) (Piotr Mardziel) | A capture mode that returns a weighted layer-norm sum of several layers' residuals, accumulated on the GPU, plus a `mlp_out` tap so an unmaterialized block can be rebuilt. |
| **A `post_norm` capture hook; a prefix-store fix** | [`bd91e4a7`](https://github.com/realmlabs-ai/vllm/commit/bd91e4a7cee42dea30d75ae38c01584141b9bd0f) (Kasra Ahmadi) | Adds one more capture point and fixes how captures are served when the prompt prefix is already stored. |
| **Adaptive draining of late capture results** | [`62759ef8`](https://github.com/realmlabs-ai/vllm/commit/62759ef8031aa36807a1bba92c0b6e268b20a6ce) (Kasra Ahmadi) | Collects capture results that finish after their request, adaptively, instead of on a fixed once-per-second tick. |

The remaining four of the eleven are three merge commits for the pull requests that brought these in and one formatting commit (`6d2fc95a`). Whether RhizoNymph has parallel implementations of any row (his repository has branches with clamping and neuron names) was **not checked**, so "Realm adds" here means "absent at `a4c8cfc1` and added by the Realm commits above", not "nobody else has built something similar".

The SAE and lens streaming consumers that MLS loads into the capture system are **not in this repository**. They are the `realm_vllm_streaming` package in `mls_research` (`integrations/vllm_streaming/`).

## 4. The re-port onto upstream `88e21037`

The goal of the 2026-12 work was to run a current upstream vLLM. The old line carried its changes on top of upstream `d0a100c87af8` (2026-05-24); the new line carries them on top of upstream [`88e210375ec5`](https://github.com/vllm-project/vllm/commit/88e210375ec5d9ec15e8f73c6b9d51ac8fa4a728) (2026-12-10, wheel version `0.35.0rc1.dev784`; the old base's wheel was `0.21.1rc1.dev268`).

Two points about the old base, because git history alone is misleading. The git merge-base of the old head with upstream is the May 24 commit, but on 2026-06-22 RhizoNymph imported upstream by a single squashed commit ([`e0ca868e`](https://github.com/realmlabs-ai/vllm/commit/e0ca868e27e2d1df872ce6773814b197ef877ba7), one parent, 2,010 files). Comparing file contents instead, 1,062 of the 1,145 files under `vllm/` and `csrc/` that changed upstream between May 24 and `a331589394` (2026-06-18) match the June 18 version in the old head and none match the May 24 version. So the old line had upstream content from about June 18 or later, while its ancestry shows May 24.

The new line is a **re-port**, not a merge of the old history: [`4760baf3`](https://github.com/realmlabs-ai/vllm/commit/4760baf306cf653ef624c9b25ea59856076ce12d) is not an ancestor of [`f58915ef`](https://github.com/realmlabs-ai/vllm/commit/f58915ef4d51c7b3ea79696761dbf134458eb6a4). The range `88e21037..f58915ef` has 5 commits, all authored by Piotr Mardziel (the port, plus the merge commits of pull requests [#6](https://github.com/realmlabs-ai/vllm/pull/6) and [#7](https://github.com/realmlabs-ai/vllm/pull/7)). **Those five authors do not describe where the code came from.** The ported capture, steering and layer-mix code originates in the work described in sections 2 and 3; its original authorship is visible only in the old range (`4760baf3`, which stays reachable on `feat/integration`). Pull request #7 is a fix found during testing: upstream's engine warm-up sends fake requests through the model before graph capture, which started the streaming consumer's GPU thread while a CUDA graph was being captured. The fix keeps those warm-up requests away from capture and refuses to plan or dispatch captures during graph capture.

What was ported (each name appears in the code of the current line; behaviour was tested as described in section 6): capture and consumers, the `post_attn`, `mlp_out` and `post_norm` capture points, layer mix, neuron steering and the late-result drain. What was not: vector steering (`--enable-steering`), packed or sharded capture layouts, and the old capture-consumer docs and examples. Those remain on the old line.

## 5. Which branch is which

| branch | head | what it is |
| --- | --- | --- |
| [`feat/integration`](https://github.com/realmlabs-ai/vllm/tree/feat/integration) (GitHub default) | `4760baf3` | The **old line**: upstream May 24 base plus RhizoNymph's work plus Realm's 11 commits. Every host except `mls2` runs this until it is redeployed. |
| [`base/upstream-88e21037`](https://github.com/realmlabs-ai/vllm/tree/base/upstream-88e21037) | `f58915ef` | The **current line**: the re-port on upstream `88e21037`, with fix #7. |
| [`base/upstream-77b6d4ea`](https://github.com/realmlabs-ai/vllm/tree/base/upstream-77b6d4ea), `port/*` | | Intermediate working branches of the port. Not for use. |

Three different things are easy to confuse:

- **The default branch** is what GitHub shows. It still shows the old line.
- **MLS's pin.** `mls_research` `main` pins this repository as a git submodule at `f58915ef4d51c7b3ea79696761dbf134458eb6a4` (mls_research [#290](https://github.com/realmlabs-ai/mls_research/pull/290), merge `8d05fce5`). A documentation-only commit after `f58915ef` does not change that pin; "pinned" and "branch head" can therefore differ without anything being wrong.
- **What runs.** Only the dev host `mls2` runs `f58915ef` (since 2026-12-17 04:45Z, dev only). All other hosts run `4760baf3`. Production moves only when Piotr Mardziel approves it.

Whether to make `base/upstream-88e21037` the default branch is a repository setting that has not been decided.

## 6. Building, pins and what was tested

**Build and install.** The install recipe, the precompiled wheels for upstream `88e210375ec5` (x86_64 sha256 `af2f58fe209ad606920d52a24c90dec334dafcde6cd7c72aac99ff08b1549b2f`, aarch64 `b134736820635c533f28e4637a48423d38e1677c12f8e9b689f63e17314c8418`) and the import check (`import vllm._C_stable_libtorch`) are in `docs/vllm/setup.md` of `mls_research`. The dependency pins (torch 2.14.0, triton 3.8.0, flashinfer-python 0.7.6.post1, transformers 5.19.0, 200 pins in all) are in `deploy/vllm/child-constraints.txt` there (the pin lines hash to `45b311f3…`).

**What was tested on `f58915ef`:** the capture unit tests on CPU; on an x86 A100, the managed MLS service with both streaming consumers, graphs and prefix caching, compared with the old fork; a start-up check on an aarch64 GH200; and the `mls2` dev canary, which MLS kept.

**Limits you should know about.**

- Some original acceptance bounds were exceeded and then accepted or re-defined by the capture owner after the results were seen, not passed as written. The largest is that capture values differ from the old fork by up to 0.119 relative error at the deepest layer, and one managed-MLS comparison failed its original per-prompt agreement rule before the rule was withdrawn as invalid.
- On the GH200 one test conversation varies more under batching on the new line than on the old.
- **Not validated on this stack:** Llama-3.1-8B, any mixture-of-experts model, behaviour under realistic production load, and a run with the older Qwen3.5 prefill kernel.
- Production, the demo host and the empower host have not been moved.
