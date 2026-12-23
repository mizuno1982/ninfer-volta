# NInfer-volta

English ｜ [中文](README.zh-CN.md)

A Volta-only fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all): the same from-scratch
C++/CUDA inference engine, trimmed to NVIDIA Tesla V100 (compute capability 7.0) and built for the
two-card reference host — 2× V100-SXM2-16GB over NVLink with tensor parallelism 2. It keeps every
model family the base runs on `sm_70` (Qwen3.5 family, Qwen3.8-Flash-Next, dense Qwen4,
Qwen4-35B-A3B, Edge0, Gemma 4, Flint, DeepSeek-V4.1-Flash, Inkling 2 Mini, Ternary Bonsai 2 and
2.5) and their `.ninfer` v3 artifacts, and serves the OpenAI, Anthropic and llama.cpp APIs from one
or two V100s on Linux.

It also integrates the Volta techniques of
[tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) — W16 hyper-connections, fast NVFP4
decode, INT8 long attention, fused allreduce epilogues, MTP prefix reuse — as opt-in paths that can
change output and are off by default. Every candidate technique's origin is traced, graded and
listed in [V100 sources](#v100-open-source-projects-integrated) and in the
[integration research record](docs/maintainer/volta-integration-research.md).

**[What's New](#whats-new)** · [Quick start](#quick-start) · [Supported GPUs](#supported-gpus) · [Supported Models](#supported-models) ·
[Performance](#performance) · [Features](#features) · [V100 sources](#v100-open-source-projects-integrated) · [Building](#building) ·
[Documentation](docs/README.md)

NInfer-volta continues NInfer-all through the NInfer-3090 line to
[NInfer](https://github.com/Neroued/ninfer); [CONTRIBUTORS.md](CONTRIBUTORS.md) credits each
upstream fork. This fork's own history starts 2026-12-20.

> [!NOTE]
> **Status.** This fork is source-complete and compiles for a single `sm_70` target with CUDA
> 12.8 or 12.9. It has been run on a V100 host: on two Tesla V100-SXM2-16GB it matches the
> production `ninfer-all` image of the same engine ([Performance](#performance)). Every
> performance number inherited from upstream was measured on other GPUs and is labeled as such.
> **The W16 model is untested**: the ported `gated_residual_w16_tp2` kernel is compile-verified
> only, no engine path references it yet, and no W16 artifact has been served on any host.
> The build identity is `Ninfer-volta v0.1.4 build <date>-<change count>`; the
> [VERSION](VERSION) file records each change's time and count, and
> [scripts/volta-bump-version.sh](scripts/volta-bump-version.sh) advances it.

The built-in [web monitor](docs/server-endpoints.md#web-monitor) is served at `/monitor`: one static
page, no sidecar. Its gauge cards are parsed client-side from `GET /metrics`; its Recent requests
and Model log cards are served by the engine from the request history (`GET /monitor/requests` and
`GET /monitor/log`, key-gated, seeded from `--request-log-jsonl` at startup); and the Chat tab posts
a typed prompt to `POST /v1/chat/completions` from the browser with the key the page holds. Cards
drag to rearrange, remembered in the browser. Generating, and the Chat tab, on the two-card
reference host:

![NInfer-volta web monitor while generating: 141.8 t/s decode, 75.5% MTP draft acceptance, 100% prefix-cache hit, Recent requests rows served from the engine's history](docs/assets/monitor-dashboard.png)

![NInfer-volta web monitor Chat tab: a typed prompt answered in the browser with the page's API key](docs/assets/monitor-chat.png)

## What's New

<!-- Novelties only: a new model, family, artifact, platform, option, endpoint, format or mode, or a measured speedup of a path that worked. No fixes of any kind (crashes, wrong output, failed starts, missed cases, regressions and the speedups that win them back, the options and defaults they bring), no guards, diagnostics, internal, CI, build, test or documentation changes, and no chronicle: a date without a novelty gets no line. One line per date, a few words per item, each linked to the document with its details; the item explains nothing: no descriptions, mechanisms, conditions, option values, model lists, measurements or hardware. Full rule: CONTRIBUTING.md, "Documentation describes the current state". -->

- **2026-12-23:** the [Muse, DeepSeek-V4.1 and Mistral 5 family
  update](docs/maintainer/volta-family-porting.md); the [Mistral 5
  adapters](docs/adapters.md#lora-adapters-on-mistral-5); the [DeepSeek-V4.1 loop
  adapters](docs/looped-deepseek.md#running-deepseek-v41-with-the-adapter); the [route choice by
  measurement](docs/device-profiles.md#where-profiles-come-from).
- **2026-12-22:** the [runtime model defaults](docs/serving.md#runtime-model-defaults) endpoint;
  the monitor's [request-history feeds and Chat tab](docs/server-endpoints.md#web-monitor); the
  [still-image decode fast paths](docs/maintainer/volta-v042-porting.md).
- **2026-12-21:** the [web monitor](docs/server-endpoints.md#web-monitor) at `/monitor`; the
  [`sm_70` image](#docker) in the GitHub Container Registry and in the release assets; [Linux
  weight uploads](docs/maintainer/artifact-container.md#device-uploads-from-the-file-cache) reuse
  blocks in the file cache.
- **2026-12-20:** [NInfer-volta](https://github.com/mizuno1982/ninfer-volta), the Volta-only fork:
  an `sm_70`-exclusive build of NInfer-all; the [build identity](#version-and-build-identity)
  `Ninfer-volta v0.1.4 build <date>-<count>`; the
  [V100 integration research](docs/maintainer/volta-integration-research.md) for the
  [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) techniques; [AnyJev decisions,
  choice calibration and shared reasoning limits](docs/decisions.md#anyjev-compatibility);
  [up to 255 choices](docs/decisions.md#typed-decisions) on more tokenizers; [AVX expert
  computation](docs/flash-experts.md#the-cpu-share); [PTQ1_0 matrix
  products](docs/gguf.md#ptq1_0-matrix-products); [faster RAM reads for PLE and
  Engram](docs/flash-tables.md#reads-from-ram).
- **2026-12-19:** host experts that do not all fit [stay in
  RAM](docs/flash-experts.md#host-experts-that-do-not-all-fit); Qwen3.8-27B, Qwen3.6-35B-A3B and
  DeepSeek-V4.1 [draft by default](docs/options.md#--spec); faster image encoding for [Inkling
  2](docs/inkling2.md#what-runs) and [DeepSeek-V4.1](docs/deepseek-v41.md#images); [six more KV
  formats](docs/memory.md#sealed-kv) for Flint and Inkling 2; the sequences of Flint, Gemma 4,
  DeepSeek-V4.1-Flash and Inkling 2 [share their attention
  caches](docs/memory.md#shared-growing-caches); [prompt log
  probabilities](docs/server-options.md#--prompt-logprobs) for `/v1/completions` with `echo`;
  [pipeline stages keep reading a lone prompt with free request
  slots](docs/maintainer/pipeline-stages.md#overlapped-prompt-chunks); [Flash-Next disk
  experts](docs/flash-experts.md#long-prompts-with-disk-experts) can share prompt calls and replay
  decode graphs.
- **2026-12-18:** [Qwen4-35B-A3B Uncensored DealignAI
  Q4_K_M](docs/qwen4-validation.md#uncensored-dealignai-q4_k_m).
- **2026-12-17:** [Version 4 artifacts](docs/weight-conversion.md#write-and-repack-v4); [Swift
  Qwen4-35B-A3B](docs/recipes.md#swift-qwen4-35b-a3b) in IQ3_XXS and IQ4_XS; [smaller Qwen4 index
  keys](docs/flash-memory.md#pooled-index-keys); [faster disk
  experts](docs/expert-disk-reads.md#how-the-experts-are-read); [faster model
  switches](docs/performance.md#weight-loading); [faster tokenizer loading and
  encoding](docs/maintainer/qwen3_5-model.md#tokenization) for Gemma 4 and Qwen.
- **2026-12-16:** [Qwen4-35B-A3B](docs/models.md#qwen4-35b-a3b) is available in NVIDIA's NVFP4 and
  ISTA-DASLab's GSQ-RCO Q3_K and Q4_K_S; the [KV cache](docs/memory.md#sealed-kv) can take 2 bits a
  value.
- **2026-12-15:** [Chat setup](docs/maintainer/launcher-profiles.md) suggests models that fit your
  GPU.
- **2026-12-14:** [DeepSeek-V4.1-Flash-1214](docs/deepseek-v41.md#deepseek-v4.1-flash-1214) is
  available with its own Engram table.
- [Full changelog](./CHANGELOG)

The base engine's own history (NInfer-all, the NInfer-3090 line and their forks, through 2026-12-21)
is inherited unchanged; the entries above name what the fork adds to it and what it brings with it,
and the full record is in [CONTRIBUTORS.md](CONTRIBUTORS.md) and the upstream repository.

## Quick start

The fast path is the published Docker image ([Docker](#docker)): pull the `sm_70`-only image,
download an artifact ([all models](#supported-models)) and serve it. Building the engine from
source ([Building](#building)) and running the binaries directly works the same way. The server
speaks the OpenAI and Anthropic APIs on http://127.0.0.1:8080/v1 and answers typed decisions there.

```bash
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

hf download WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3 \
  Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer --local-dir models

# One Tesla V100-SXM2-16GB (measured upstream on this card at 241,664 tokens of context):
docker run --rm --gpus all -p 8080:8080 -v "$PWD/models:/models:ro" \
  ghcr.io/mizuno1982/ninfer-volta:sm70 \
  serve /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --model-id qwen38-27b --max-context 131072

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-27b","messages":[{"role":"user","content":"Hello"}]}'

curl http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": {"ticket": "My card was charged twice for one order."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "payments and refunds", "shipping": "deliveries"}},
    "urgent": {"type": "noul", "instructions": "Does the customer need a reply within the hour?"}}}'
```

The second request is a [typed decision](docs/serving.md#typed-decisions): each answer comes with the
probability of every option, read from the model's first-token log probabilities of the labels.

From source, the same server is `./build/apps/serve/ninfer-serve` after the [build](#building)
(`scripts/fetch-media-sources.sh`, one `cmake` configure and build). On the two-card reference
host, `--devices 0,1 --tensor-parallel` divides the model over both V100s over NVLink; this
repository's [compose.yaml](compose.yaml) serves that split with its measured `v100` profile
(`docker compose up -d --wait`). Flags for every model and memory size, and the launch recipes:
[docs/recipes.md](docs/recipes.md), each also a [configuration file](docs/cli.md#launch-configuration-files)
in `configs/` that `--config` reads. These commands ran on that host; the status note above and
[Performance](#performance) scope what is verified.

## Supported GPUs

**Tesla V100 only** (compute capability 7.0, `sm_70`). This fork is optimized exclusively for Volta:
its build compiles a single `sm_70` target, and every kernel route, device profile and integration in
this repository targets that architecture. The base engine's other architectures — Turing `sm_75`,
Ampere `sm_80`/`sm_86`, Ada `sm_89`, Blackwell `120a` — are not compiled here, and running this fork
on those cards is not supported. It builds with CUDA 12.8 or 12.9; the upstream CUDA 13.x release
line carries no `sm_70` target.

| GPU | Memory | Notes |
|---|---|---|
| Tesla V100-SXM2-16GB | 16 GB | The reference card; an NVLink pair runs `--devices 0,1 --tensor-parallel` |
| Tesla V100-SXM2-32GB | 32 GB | Built-in device profile (the Q8 MoE prefill frontier) |
| Tesla V100-PCIe-16GB / 32GB | 16 / 32 GB | Calibrated once at first start |

*Click a section to expand it.*

<details>
<summary><b>What fits in 16 GB</b> — inherited measurements on the Tesla V100-SXM2-16GB</summary>

| Runs | Context |
|---|---|
| Gemma 4 26B-A4B Q4_0 | 61,440 tokens |
| Qwen3.8-27B GSQ-RCO IQ3_S | 241,664 tokens |
| The official Qwen3.8-27B with `--embedding-q4 --lm-head-q4` | — |
| Inkling 2 Mini with its experts in host memory | — |

These are upstream measurements on the same card and architecture; this fork re-verifies them on its
`sm_70` build ([Performance](#performance) reports the one comparison run so far). The larger MoE
families (Qwen3.8-Flash-Next, Edge0, DeepSeek-V4.1-Flash) stream their experts from pinned host
memory or disk.

</details>

<details>
<summary><b>Volta routes and limits</b> — what `sm_70` runs, and what it does not</summary>

- **Volta kernel routes.** The `sm_70` build runs its own small-T, attention and prompt routes over
  emulated Ampere warp primitives (shuffle, shared memory, FP32 FMA and dp4a replacing `cp.async`,
  `ldmatrix` and `m16n8`). The QPN fused-dequant NVFP4 GEMM family is Volta-exclusive and is this
  fork's primary dense-projection path.
- **Device profiles.** V100 profiles are built in; the `70` build runs its own routes, so the V100
  profiles hold only the GDN prefill switch, the GGUF load schedules and, for the SXM2 32 GB card,
  the Q8 MoE prefill frontier. Other V100 variants calibrate once at first start (about 12 seconds),
  and `ninfer-calibrate` measures again after a driver or clock change
  ([device profiles](docs/device-profiles.md)).
- **Not available on Volta.** NVFP4 expert weights (the `120a` W4A4 route), the FP8 A8 / NVFP4 W4A4
  tensor-core routes, the NVFP4 KV-cache prompt kernel and programmatic dependent launches are not
  compiled. Artifacts that require them — Qwen3.6-35B-A3B NVFP4, the Edge0 NVFP4 latent experts, the
  Inkling 2 NVFP4 expert banks — do not run here; use their Q4/Q8 or host-expert forms.
- **Speed per card.** [Performance](docs/performance.md) lists the measured rates; this fork's own
  V100 measurement is the A/B against the production image below
  ([report](reports/2026-12-21-v100-ab-vs-production.md)).

</details>

## Supported Models

Each name links to its Hugging Face card. `hf download REPO FILE.ninfer --local-dir models` fetches a file, and the
programs also take the repository itself in place of a path ([artifacts from the Hub](docs/cli.md#artifacts-from-the-hugging-face-hub)).
The Bonsai, GSQ-RCO, looped, Flash-Next, Edge0, Qwen4-35B-A3B, Gemma 4, Flint, DeepSeek-V4.1-Flash and Inkling 2 artifacts use formats that only this engine reads.
Rows go from the fewest bits per weight to the most.
✓ means the artifact carries the component, — that it does not.
Drafting lists the drafters the artifact carries; a linked one is an artifact of its own.
Flash-Next, Edge0, Qwen4-35B-A3B and DeepSeek-V4.1-Flash models also need an n-gram table, an artifact of its own:
their Notes link it, and [N-gram tables](#n-gram-tables) lists them all.

**Volta compatibility.** This catalog lists upstream artifacts; on this `sm_70`-only fork an artifact
runs only if its weight format is compiled for Volta. Artifacts that need a `120a`/NVFP4-expert or
FP8 tensor-core route — the Qwen3.6-35B-A3B NVFP4 row, the Edge0 NVFP4 latent experts, the Inkling 2
NVFP4 banks — do **not** run here; use the same model's other weight variants (groupwise-int, Q3_K /
IQ4_NL, MXFP8, or experts in host memory). Everything else in the table is a Volta route or a
host/disk placement that does not need a non-Volta tensor core.

### Ternary Bonsai 2 27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Ternary Bonsai 2 27B](https://huggingface.co/WaveCut/Ternary-Bonsai-2-27B-NInfer-v3) | 8.87 | ternary, 2.125 bits | ✓ | MTP<br>DFlash2<br>Proposal head | Bonsai-trained MTP head and DFlash2 adapter |

### Ternary Bonsai 2.5 27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [PTQ1_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) | 6.17 | ternary PTQ1_0, 1.75 bits | ✓ | MTP<br>Proposal head | PrismML's MTP head; the longest windows |
| [PQ2_0](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PQ2_0-NInfer-v3) | 7.37 | ternary, 2.125 bits | ✓ | MTP<br>Proposal head | PrismML's MTP head; the faster prompts |

### Qwen3.8-27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3) | 13.99 | GGUF blocks, 3.5 bits | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | ISTA-DASLab's GGUF blocks byte for byte with a Q6_K MTP head |
| [Official](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | The official artifact, which the reference tables use |
| [Abliterated](https://huggingface.co/WaveCut/Huihui-Qwen3.8-27B-abliterated-NInfer-v3) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | The official recipe |
| [Uncensored, HauhauCS Aggressive](https://huggingface.co/WaveCut/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-DFlash2-NInfer-v3) | 19.03 | groupwise-int (Q4/Q5) | ✓ | MTP<br>DFlash2<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | The tune's MTP head |
| [MXFP8-CRACK](https://huggingface.co/WaveCut/Qwen3.8-27B-MXFP8-CRACK-NInfer-v3) | 16.96 | groupwise-int | ✓ | MTP<br>Proposal head<br>[DSpine](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | Without bundled DFlash2 adapter |
| [DSpine Drafter (Tencent)](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3) | 2.27 | Q8 layers and a BF16 code bridge | — | — | Drafter artifact loaded with `--spec dspine --draft-model` beside any Qwen3.8-27B artifact |

### Looped Qwen3.8-27B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapter v3.1.2](https://huggingface.co/WaveCut/Looped-Qwen3.8-27B-Adapter-NInfer-v3) | 0.23 | FP32, as published | — | — | An overlay: `--loop-adapter` attaches it to the official, GSQ-RCO IQ3_S, Ternary Bonsai 2 or 2.5 artifact above; with the official, a mean of 24.75 of 30 on AIME 2025 over four seeds under the release's protocol and grader, against 23.75 for the release's vLLM plugin on the BF16 weights (the base model: 21.75) |

The v3.1 loop adapter runs three passes over layers 24-39 with LoopCD-Hidden on the last; the base
artifact keeps its own drafters, and without `--loop-adapter` it runs as before
([looped Qwen3.8-27B](docs/looped-qwen.md)).

### Qwen3.6-35B-A3B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [NVFP4](https://huggingface.co/WaveCut/Qwen3.6-35B-A3B-NVFP4-NInfer-v3) | 21.04 | NVFP4 experts, Q8 projections | ✓ | MTP<br>DFlash2<br>Proposal head | RedHatAI's NVFP4 experts code for code, incoai's DFlash2 drafter; `sm_120a` GPUs only |

### Qwen3.8-Flash-Next

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Coder GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Coder-IQ1_M-NInfer-v3) | 30.76 | GGUF blocks | ✓ | MTP<br>DFlash2 | Expert-pruned coding build, 256 experts per layer; shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) or [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)) |
| [GSQ-RCO Q2_0](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-NInfer-v3) | 38.23 | GGUF blocks: ISTA-DASLab's GSQ-RCO 2.4 bits | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) or [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)) |
| [UD-IQ2_XS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ2_XS-NInfer-v3) | 47.43 | GGUF blocks: Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) or [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)) |
| [GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-NInfer-v3) | 54.24 | GGUF blocks: ISTA-DASLab's GSQ-RCO 3.5 bits | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) or [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)) |
| [UD-IQ3_XXS](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-UD-IQ3_XXS-NInfer-v3) | 54.66 | GGUF blocks: Unsloth Dynamic v3.1 | ✓ | MTP<br>DFlash2 | Shared-Q8_0 MTP, incoai's Q4_0 DFlash2 drafter; requires an n-gram table ([IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) or [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3)) |

### Looped Qwen3.8-Flash-Next

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapter](https://huggingface.co/WaveCut/Looped-Qwen3.8-Flash-Next-Adapter-NInfer-v3) | 0.26 | FP32, as published | — | — | An overlay: `--loop-adapter` attaches it to the Q2_0, IQ3_S, UD-IQ2_XS or UD-IQ3_XXS artifact above; the Coder IQ1_M build, with 256 experts a layer, refuses it |

The merged loop adapter (`ckpt_final`) runs two passes over layers 16-31; the base artifact keeps
its drafters, and without `--loop-adapter` it runs as before
([Looped Qwen3.8-Flash-Next](docs/looped-qwen.md#looped-qwen38-flash-next)).

### Qwen4-35B-A3B

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [UD-IQ1_S](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-v3) | 10.10 | GGUF blocks, IQ1_S to IQ2_XS experts | ✓ | MTP | Unsloth's UD-IQ1_S GGUF byte for byte, its Q4_K hyper-connection matrices in Q8_0; requires an n-gram table ([IQ4_NL or Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)) |
| [UD-IQ4_XS](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3) | 20.15 | GGUF blocks, IQ4_XS and Q4_K experts | ✓ | MTP | Unsloth's UD-IQ4_XS GGUF byte for byte, its Q6_K and Q5_K hyper-connection matrices in Q8_0; requires an n-gram table ([IQ4_NL or Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)) |
| [UD-Q4_K_M](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3) | 23.11 | GGUF blocks, IQ4_XS to Q6_K experts | ✓ | MTP | Unsloth's UD-Q4_K_M GGUF byte for byte, its MTP block's Q5_K hyper-connection matrices in Q8_0; requires an n-gram table ([IQ4_NL or Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)) |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-v3) | 36.67 | GGUF Q8_0 blocks | ✓ | MTP | Unsloth's Q8_0 GGUF byte for byte; requires an n-gram table ([Q8_0 or IQ4_NL](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3)) |

The **W16** profile of this model — the 16-wide hyper-connection chain — is a separate
conversion, not a published artifact: the host's conversion output holds it as an NInfer v2
container, which this engine does not load. [How to run it, and what it does today](docs/qwen4-35b-a3b.md#serving-the-w16-artifact).

### Edge0

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Edge0-120B q3k](https://huggingface.co/WaveCut/Edge0-120B-q3k-NInfer-v3) | 34.60 | Q3_K/IQ4_NL latent experts, Q4_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; every expert on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) or [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)) |
| [Edge0-145B q3k](https://huggingface.co/WaveCut/Edge0-145B-q3k-NInfer-v3) | 47.43 | Q3_K/IQ4_NL latent experts, Q8_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; experts in host memory or on disk on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) or [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)) |
| [Edge0-120B NVFP4](https://huggingface.co/WaveCut/Edge0-120B-NVFP4-NInfer-v3) | 39.58 | NVFP4 latent experts, Q4_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; every expert on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) or [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)) |
| [Edge0-145B NVFP4](https://huggingface.co/WaveCut/Edge0-145B-NVFP4-NInfer-v3) | 54.41 | NVFP4 latent experts, Q8_0 encoders and decoders | ✓ | MTP | Edge0's release byte for byte, base model's Vision tower; experts in host memory or on disk on one 48 GB card; requires an n-gram table ([FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) or [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3)) |

### Gemma 4

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Gemma 4 31B it heretic i1-IQ4_XS](https://huggingface.co/WaveCut/gemma-4-31B-it-heretic-i1-IQ4_XS-DFlash-DSpark-NInfer-v3) | 18.89 | GGUF IQ4_XS blocks | — | DFlash<br>DSpark | coder3101's heretic (decensored) tune in mradermacher's imatrix GGUF byte for byte; manateelazycat's DFlash drafter for the tune, Hikari07jp's DSpark drafter for the original 31B |
| [Gemma 4 26B-A4B it QAT](https://huggingface.co/WaveCut/gemma-4-26B-A4B-it-QAT-Q4_0-MTP-NInfer-v3) | 14.75 | GGUF Q4_0 blocks | ✓ | MTP | Google's QAT GGUF byte for byte; MTP is Google's QAT assistant |
| [Gemma 4 31B it QAT](https://huggingface.co/WaveCut/gemma-4-31B-it-QAT-Q4_0-MTP-NInfer-v3) | 17.77 | GGUF Q4_0 blocks | ✓ | MTP | Google's QAT GGUF byte for byte, the dense model; MTP is Google's QAT assistant for it |

### Flint

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Flint UD-Q4_K_XL](https://huggingface.co/WaveCut/Flint-UD-Q4_K_XL-NInfer-v3) | 23.38 | GGUF blocks, Q8_0 to IQ3_S | — | — | Unsloth's UD-Q4_K_XL GGUF byte for byte; drafts by context lookup |

### DeepSeek-V4.1-Flash

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [GSQ-RCO IQ1_M](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ1_M-NInfer-v3) | 117.18 | GGUF blocks, IQ1_S to IQ2_S experts | ✓ | DSpark | ISTA-DASLab's GGUF byte for byte; experts in host memory or on disk; vision tower (images); DSpark drafter (`--spec dspark`) or context lookup; requires the [Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) |
| [GSQ-RCO Coder IQ2_XXS](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-NInfer-v3) | 71.85 | GGUF blocks, IQ1_M to IQ2_XS experts | ✓ | DSpark | ISTA-DASLab's expert-pruned coding build byte for byte, 192 of 384 experts per block; otherwise as the IQ1_M artifact; requires the [Engram table](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) |

### Looped DeepSeek-V4.1-Flash

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Loop adapters](https://huggingface.co/WaveCut/Looped-DeepSeek-V4.1-Flash-Adapter-NInfer-v3) | 0.13 each | FP32, as published | — | — | Two overlays, checkpoints `r5a-000300` and `r5a-000250`: `--loop-adapter` attaches either to the IQ1_M or Coder IQ2_XXS artifact above |

Either checkpoint runs two passes over blocks 24-35, `r5a-000250` with LoopCD 0.3; the base
artifact keeps its drafter and vision tower, and without `--loop-adapter` it runs as before
([Looped DeepSeek-V4.1](docs/looped-qwen.md#looped-deepseek-v41)).

### Inkling 2 Mini

| Model | Size, GiB | Weights | Vision | Drafting | Notes |
|---|---:|---|:-:|---|---|
| [Inkling 2 Mini UD-IQ1_M](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ1_M-NInfer-v3) | 8.87 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 down banks | ✓ | DSpark<br>DFlash2 | Unsloth's UD-IQ1_M GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini GSQ-RCO IQ2_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ2_S-NInfer-v3) | 9.75 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 and IQ4_NL down banks; BF16 token table and relative projections | ✓ | DSpark<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ2_S GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-Q2_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q2_K_XL-NInfer-v3) | 10.07 | GGUF blocks, IQ1_S to IQ2_S [gate; up], Q2_0 and NVFP4 down banks | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q2_K_XL GGUF byte for byte, its one MXFP4 bank as the same values in Q8_0; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini GSQ-RCO IQ3_S](https://huggingface.co/WaveCut/Inkling-2-Mini-GSQ-RCO-IQ3_S-NInfer-v3) | 12.03 | GGUF blocks, IQ1_S to IQ3_S [gate; up], IQ4_NL and Q2_0 down banks; BF16 token table and relative projections | ✓ | DSpark<br>DFlash2 | ISTA-DASLab's GSQ-RCO IQ3_S GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini APEX-I MiniPlus V2.1](https://huggingface.co/WaveCut/Inkling-2-Mini-APEX-I-MiniPlus-V2.1-NInfer-v3) | 13.48 | GGUF blocks, IQ3_XXS and IQ3_S experts | ✓ | DSpark<br>DFlash2 | IsValorum's APEX-I MiniPlus GGUF byte for byte with its Q8_0 vision tower; Unsloth's DSpark drafter; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-Q3_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q3_K_XL-NInfer-v3) | 14.09 | GGUF blocks, NVFP4 and IQ3 experts | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q3_K_XL GGUF byte for byte; otherwise as UD-IQ4_XS |
| [Inkling 2 Mini UD-IQ4_XS](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-IQ4_XS-NInfer-v3) | 16.05 | GGUF blocks, NVFP4 experts in 20 of 24 layers | ✓ | DSpark<br>DFlash2 | Unsloth's UD-IQ4_XS GGUF byte for byte; Q8_0 vision tower (images); DSpark drafter, by default for one request at a time, incoai's DFlash2 drafter (`--spec dflash2`) or context lookup |
| [Tess-4.5-26B-A3B NVFP4](https://huggingface.co/WaveCut/Tess-4.5-26B-A3B-NVFP4-NInfer-v3) | 17.69 | GGUF blocks, NVFP4 experts in 20 of 24 layers | ✓ | DSpark<br>DFlash2 | Migel Tissera's [agentic-coding fine-tune](docs/inkling2.md#tess-45) of Inkling 2 Mini, the author's NVFP4 GGUF byte for byte; Q8_0 vision tower; IQ4_NL DSpark drafter |
| [Inkling 2 Mini UD-Q8_K_XL](https://huggingface.co/WaveCut/Inkling-2-Mini-UD-Q8_K_XL-NInfer-v3) | 19.07 | BF16 attention, head and token table; MXFP8 experts in layers 20-23, NVFP4 in the other 20 | ✓ | DSpark<br>DFlash2 | Unsloth's UD-Q8_K_XL GGUF byte for byte except layers 20-23's BF16 experts, the same values in MXFP8; a card of 24 GB, or host experts; otherwise as UD-IQ4_XS |

Tencent's [DSpine drafter for Qwen3.8-27B](https://huggingface.co/WaveCut/Qwen3.8-27B-DSpine-b16-NInfer-v3)
(2.27 GiB, Q8 layers and a BF16 code bridge) is an artifact of its own, which
`--spec dspine --draft-model` loads beside any Qwen3.8-27B artifact.

### N-gram tables

A model names the table it was converted with by digest; pass the table with `--ngram-table`.

Every Qwen3.8-Flash-Next and Edge0 model reads either of these two tables. The engine accepts any
table of the model's shape, in any row format
([another table of the same shape](docs/qwen3-8-flash-next.md#another-table-of-the-same-shape)).
Perplexity: the first 40 KB of WikiText, INT8 KV, one A40.

| Table | Size, GiB | Rows | Hot-row profile | Named by | Perplexity: Flash-Next Q2_0 · Edge0-120B-q3k |
|---|---:|---|:-:|---|---|
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen3.8-Flash-Next-ngram-table-NInfer-v3) | 26.92 | IQ4_NL blocks, 90 bytes a row: the GSQ-RCO and Unsloth releases' table byte for byte | ✓ | Flash-Next builds, Coder | 2.542153 · 5.017691 |
| [FP8](https://huggingface.co/WaveCut/Edge0-ngram-table-FP8-NInfer-v3) | 48.38 | FP8 E4M3 codes and an FP16 scale, 162 bytes a row: Edge0's `ple-fp8.gguf` codes byte for byte, its one scale in every row | ✓ | Edge0 builds | 2.531971 · 4.964565 |

Qwen4-35B-A3B models read either of its two tables, 128 values a row; Flash-Next's and Edge0's
tables do not fit them. Perplexity: the first 40 KB of WikiText, BF16 KV, one RTX A6000.

| Table | Size, GiB | Rows | Hot-row profile | Named by | Perplexity: UD-Q4_K_M · Q8_0 |
|---|---:|---|:-:|---|---|
| [IQ4_NL](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3) | 10.73 | IQ4_NL blocks, 72 bytes a row: the table shard of Unsloth's UD-IQ1_S to UD-Q4_K_XL byte for byte | — | UD-IQ1_S, UD-IQ4_XS, UD-Q4_K_M | 6.586407 · 6.560306 |
| [Q8_0](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3) | 20.27 | Q8_0 blocks, 136 bytes a row: the table shard of Unsloth's Q8_0 and UD-Q6_K to UD-Q8_K_XL byte for byte | — | Q8_0 | 6.582979 · 6.565311 |

DeepSeek-V4.1-Flash models read the Engram table, the release's IQ4_NL rows with a hot-row profile
(`--ngram-residency ram-hot`).

| Table | Size, GiB | Rows | Hot-row profile | Named by |
|---|---:|---|:-:|---|
| [Engram](https://huggingface.co/WaveCut/DeepSeek-V4.1-Flash-Engram-IQ4_NL-NInfer-v3) | 103.32 | IQ4_NL blocks: the release's rows | ✓ | GSQ-RCO IQ1_M, Coder IQ2_XXS |

The official NInfer artifacts (Qwen3.6-27B, Qwen3.6-35B-A3B and Qwen3.8-27B, `groupwise-int` and
`nvfp4`) load too; the [documentation map](docs/README.md#model-artifacts) links them. Weight
conversion shows how the [Bonsai](docs/weight-conversion.md#ternary-bonsai-2-and-25-27b) and
[GSQ-RCO](docs/weight-conversion.md#a-mixed-precision-qwen38-27b-gguf) artifacts are built.

## Performance

**This fork has been measured on a V100 host**: two Tesla V100-SXM2-16GB, against the production
`ninfer-all` image of the same engine, with the same artifact, flags and workload, each arm with
its own device-profile calibration and both resolving to the same route catalog. The two arms run
the same gates, and the fork matches the production image within the production arm's own
repetition spread — parity, not a speedup. The numbers inherited from upstream and measured on
other GPUs follow, labeled as such; per the base engine's own lesson that inherited route tables
were wrong by 12–41% on re-measured hardware, every route this fork has not re-measured on `sm_70`
is treated as a hypothesis, not a result.

| Measurement | Production `ninfer-all` | This fork | Published image |
|---|---|---|---|
| Decode, 8 concurrent requests (tok/s) | 270.7 / 283.9 / 283.7 | 269.2 / 285.3 / 284.1 | 270.3 / 286.2 / 285.9 |
| Decode, 4 concurrent requests (tok/s) | 242.4 / 244.1 | 239.3 / 242.1 | 244.1 / 238.3 |
| Decode, one request (tok/s) | 117.5 / 121.2 | 119.3 / 116.4 | 120.8 / 120.3 |
| Cold prefill, 128K prompt (tok/s) | 4.01k / 4.04k | 4.01k / 4.04k | 4.03k / 4.06k |
| Time to first token, 128K cold prefill (ms) | 31.8 / 31.5 | 31.8 / 31.5 | 31.6 / 31.3 |
| Server gates (math, capital, follow) | 3 / 3 | 3 / 3 | 3 / 3 |
| Restarts in the round | 0 | 0 | 0 |

Each cell lists the repetitions of one round. The workload is `Qwen4-35B-A3B-UD-IQ4_XS` over the
two cards as two pipeline stages, an `int8` KV cache, MTP drafting, and a 127K-token prompt
with an empty prefix cache; the conditions and the caveats are in the
[report](reports/2026-12-21-v100-ab-vs-production.md).

The numbers upstream measured on the Tesla V100-SXM2-16GB — repeated in
[Supported GPUs](#supported-gpus) — are Gemma 4 26B-A4B Q4_0 at 61,440 tokens of context, and
Qwen3.8-27B GSQ-RCO IQ3_S at 241,664 tokens. This fork re-verifies them on its `sm_70` build.

*Click a section to expand it.*

<details>
<summary><b>What the engine does, measured upstream (on RTX cards, not V100)</b></summary>

Inherited from NInfer-all; one card each, greedy, one request unless a line says otherwise. These
are upstream measurements on other architectures, not results for this fork's `sm_70` build.

- **Ternary Bonsai 2 27B** decodes up to 397 tok/s on an RTX 5090 with DFlash2 and fills a
  978,944-token window with all three planted codes found (September 2026).
- **Ternary Bonsai 2.5 27B** decodes up to 349 tok/s and finds every code at 1,048,576 tokens
  (November 2026); both ternary forms decode faster than PrismML's own llama.cpp fork on the RTX
  PRO 6000, 5090 and 4090.
- **Qwen3.8-27B** holds 872,448 tokens of context on an RTX 5090 and decodes up to 237 tok/s.
- **Qwen3.8-Flash-Next** decodes 138 tok/s with every expert on one RTX PRO 6000 and 96 tok/s with
  its experts in host memory on one RTX 5090.
- **DeepSeek-V4.1-Flash** decodes 52 tok/s on one RTX 5090 with its 106.7 GiB of experts in host
  memory.
- **Inkling 2 Mini** decodes 182 tok/s on an RTX 5090, 1.4 to 2.8 times llama.cpp's rate across 25
  cards, and runs on an 8 GB card with its experts in host memory.

The full per-card tables, with conditions and baselines, are on the
[performance page](docs/performance.md). This fork's own V100 measurement reports will be kept in
the [reports/](reports/) directory.

</details>

## Features

The capability descriptions below are inherited from NInfer-all and all remain in this fork's
source. Where a bullet cites a measurement, it was measured upstream on an RTX or TITAN card and is
labeled with that card; this fork's `sm_70` numbers are pending. Routes that need a non-Volta
architecture are marked.

*Click a section to expand it.*

<details>
<summary><b>Models and weight formats</b> — Qwen3.5 family, GGUF block formats, Ternary Bonsai 2 and 2.5, loop adapters, Flash-Next, Gemma 4, Flint, DeepSeek-V4.1-Flash, Inkling 2 Mini</summary>

- **Qwen3.5 family.** Dense and MoE (`Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`) with MTP,
  DFlash (35B-A3B) and DFlash2 (Qwen3.8-27B, 35B-A3B) drafters, Vision for images and video, and
  `groupwise-int`, FP8, NVFP4 and ternary weights. Native MoE routed experts can stay in pinned
  host memory or the artifact's files, brought into whole-layer GPU banks with an optional device
  cache ([expert residency](docs/maintainer/qwen3_5-model.md#routed-expert-residency)). NVFP4
  expert banks prefill through W4A4 and need a `120a` build — **not compiled on this Volta fork**,
  so NVFP4-expert artifacts (Qwen3.6-35B-A3B NVFP4, the Edge0 NVFP4 latent experts, the Inkling 2
  NVFP4 banks) do not run here; the same models' other weight variants — `groupwise-int`, Q3_K /
  IQ4_NL, MXFP8, or experts in host memory — do.
- **GGUF block formats.** Releases that pick a ggml type per tensor, such as ISTA-DASLab's GSQ-RCO,
  convert without requantization and multiply their blocks in place. The 3.5-bit Qwen3.8-27B IQ3_S
  release holds 10.95 GiB of weights instead of 15.9, scores WikiText-2 perplexity 7.071 (the
  official artifact: 7.286) and decodes at 59.9 tok/s against the official artifact's 40.3 on an
  RTX 3090 ([GGUF block formats](docs/gguf.md)).
- **Ternary Bonsai 2 27B.** PrismML's [ternary Qwen3.8-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf)
  runs from `t2_g128_fp16` weights: 2.125 bits per weight, imported without rounding, with the
  Hadamard rotations fused into the norms and gates and integer activations for its projections.
  The `bonsai2_27b_ternary` recipe adds ProCreations' MTP head and DFlash2 adapter and an exact
  proposal head.
- **Ternary Bonsai 2.5 27B.** PrismML's [second ternary release](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF)
  in both of its forms: PQ2_0 as `t2_g128_fp16`, and PTQ1_0 (1.75 bits per weight) as its own
  28-byte blocks, multiplied in place by kernels of their own. Both artifacts carry PrismML's MTP
  head in its Q4_0 blocks, the release's Vision tower and an exact proposal head
  ([measurements](docs/performance/bonsai-2-5-2026-11.md)).
- **Loop adapters.** Jason Titus's [Looped Qwen3.8-27B](docs/looped-qwen.md) adapter runs the
  core layers 24-39 three times a token with low-rank updates and LoopCD-Hidden on the last pass,
  over any Qwen3.8-27B artifact of its geometry: the official and GSQ-RCO IQ3_S weights and Ternary
  Bonsai 2 and 2.5. `--loop-adapter` attaches the published adapter, an overlay file of its own, to
  any of them. Every pass keeps its own keys, values and states; the context cache, CUDA Graphs,
  every drafter, pipeline stages and tensor parallelism run per visit, and `--loop-passes`,
  `--loop-cd-omega` and `--loop-cd-ref` change the depth and LoopCD at startup. His
  [Looped Qwen3.8-Flash-Next](docs/looped-qwen.md#looped-qwen38-flash-next) adapter runs layers
  16-31 of Flash-Next twice a token the same way, its router and shared expert updated too, with
  the experts on the GPUs, in host memory or on disk, and his
  [Looped DeepSeek-V4.1-Flash](docs/looped-qwen.md#looped-deepseek-v41) adapter runs blocks 24-35
  of DeepSeek-V4.1-Flash twice, each pass entering its four hyper-connection streams anew.
- **Qwen3.8-Flash-Next.** The 125B-parameter MoE (512 experts, about 6B active) from the GSQ-RCO
  GGUF releases, with its experts on the GPUs, in pinned host memory with a GPU cache
  (`--expert-residency host`) or in the artifact's files read into a GPU cache
  (`--expert-residency disk`, under 1 GB of RAM). It serves up to eight requests with prefix reuse,
  structured output, images and video, and MTP drafting. On two RTX 5090s the Q2_0 release scores
  93.3% on AIME 2025 and 86.4% on GPQA-Diamond ([Qwen3.8-Flash-Next](docs/qwen3-8-flash-next.md)).
- **Gemma 4 26B-A4B.** Google's QAT Q4_0 GGUF release, imported block for block (13.4 GiB), or a
  mixed-format GGUF of it: the sliding-window and full-attention blocks (the latter caching values
  only), the dense MLP beside 128 routed experts, every `--kv-dtype` format, up to eight concurrent
  requests with prefix reuse through host memory and shared system prompts, tool calls and
  structured output, images and video through the release's vision tower (on the
  GPU, streamed from pinned memory or on CPU threads), and Google's multi-token-prediction assistant
  for speculative decoding. On an RTX 3090 it prefills a 10,000-token prompt at 6,045 tok/s and decodes at 215
  tok/s, 190 after 10,000 tokens, against llama.cpp's 4,697, 169 and 152 on the same GGUF; with two
  drafts a round chat answers decode at 291 tok/s instead of 209 ([Gemma 4](docs/gemma4.md)).
- **Gemma 4 31B.** The dense model from Google's QAT Q4_0 GGUF (16.4 GiB on the GPU) with its own
  QAT assistant and the vision tower, on one 24 GB card: on an RTX 3090 it holds 101,376 tokens of
  F16 context and decodes 42 tok/s plainly, 95 to 110 tok/s with two drafts a round
  ([Gemma 4 31B](docs/gemma4.md#gemma-4-31b)).
- **Flint.** Recursive's 39.8B coding MoE (2.5B active), from a llama.cpp GGUF such as Unsloth's
  UD-Q4_K_XL, imported block for block (23.4 GiB): sliding-window and position-free full-attention
  blocks with learned sinks, 256 routed experts beside a shared one, up to eight concurrent
  requests with prefix reuse through host memory, the model's own reasoning, GLM-4.7 tool calls,
  structured output, typed decisions, context-lookup drafting, and experts on the GPU, in pinned
  host memory or in the artifact's files. On an RTX 5090 it prefills a 10,000-token prompt at
  14,656 tok/s and decodes at 348 tok/s, 315 after 10,000 tokens, against llama.cpp's 8,679, 223
  and 209 on the same GGUF; on an RTX 3090, with its experts in host memory, at 5,755, 161 and 140
  against llama.cpp's 2,553, 80 and 77 with four blocks' experts on the CPU
  ([Flint](docs/flint.md)).
- **DeepSeek-V4.1-Flash.** DeepSeek's 40-block MoE (384 routed experts, 6 per token) from
  ISTA-DASLab's GSQ-RCO IQ1_M GGUF, imported block for block, with its Engram table: four-stream
  hyper-connections, latent attention over a 128-position window and indexer-selected compressed
  latents with the release's FP8 and FP4 roundings, Engram rows read from the table's file or
  RAM, up to eight concurrent requests with prefix reuse through host memory, reasoning, DSML
  tool calls, structured output, typed decisions, images through the release's vision tower, the
  release's DSpark drafter and context-lookup drafting. Its 106.7 GiB of
  routed experts stay in pinned host memory or in the artifact's files, read into bounded
  buffers rather than mapped, and CPU threads compute a share of each decode call's missing host
  experts. Prompts run block by block in spans of up to 16,384 tokens, so each block's experts
  cross the bus once per span. On one RTX 4090 with its experts in host memory it decodes at 31.4
  to 38.9 tok/s and prefills 8,086 tokens at 938 tok/s; on the same host
  Strata 0.2.6 decodes at 34 to 40 tok/s and prefills at 635 to 690
  ([DeepSeek-V4.1-Flash](docs/deepseek-v41.md)).
- **Inkling 2 Mini.** Thinking Machines' looped 26.4B MoE (3.4B active per token), the engine's
  first looped transformer, from Unsloth's UD-IQ4_XS GGUF (15.4 GiB), its UD-IQ1_M to UD-Q3_K_XL (8.2 to 13.4 GiB), its UD-Q8_K_XL (18.5 GiB),
  IsValorum's APEX-I MiniPlus (12.8 GiB) or ISTA-DASLab's GSQ-RCO IQ2_S and IQ3_S (8.4 and 10.6 GiB) imported block for block: 24 stored layers run as 48 visits, the 12 core layers three
  times with messages between passes, sliding-window and full attention with a learned distance
  table and sinks, depth attention over the earlier layers' states, 128 routed experts, up to eight
  concurrent requests with prefix reuse through host memory, the model's own reasoning and tool-call
  blocks, structured output, typed decisions, images through the release's vision tower, the
  release's DSpark drafter, incoai's DFlash2 drafter (`--spec dflash2`) and context-lookup drafting,
  and experts on the GPU, in pinned host
  memory or in the artifact's files. On an RTX 3090 it prefills a 10,000-token prompt at 2,031 tok/s
  and decodes at 111.4 tok/s, 95.9 after 10,000 tokens, against llama.cpp's 1,228, 58.6 and 55.9 on
  the same GGUF; DSpark decodes greedy answers 1.14 to 1.41 times as fast
  ([Inkling 2 Mini](docs/inkling2.md)).
- **CPU share of host and disk experts.** With Flash-Next, Gemma 4, Flint, Inkling 2 or native Qwen3.5/3.6
  MoE experts off the GPU, or DeepSeek-V4.1-Flash's experts in host memory, CPU threads compute a
  share of each decode call's cache misses from host memory while the GPU copies the rest, bit for
  bit equal to the GPU's products (`--expert-dma-share auto`). The pool takes `min(physical cores, usable CPUs / 2)` threads by
  default, where usable CPUs are the affinity mask bounded by a container's CPU quota (15 threads
  on a 30-CPU quota); `--expert-cpu-threads N` sets another count
  ([common options](docs/cli.md#common-options)).

</details>

<details>
<summary><b>Speculative decoding</b> — MTP, DFlash, DFlash2, DSpark, DSpine, n-gram copying and context lookup</summary>

- MTP, DFlash and DFlash2 with 1 to 15 drafts; the artifact's proposal head drafts by default when it
  stores one. Under MTP and DFlash a sampled request keeps a draft only while it equals the model's
  own keyed draw, so every emitted token is the model's sample; DFlash2 verifies its proposal
  distribution by rejection sampling.
- Gemma 4 drafts with Google's multi-token-prediction assistant (`--spec mtp`, 1 to 7 drafts), four
  blocks that read the model's own KV cache; its verification rows are bit for bit plain decode rows,
  so the output is the one plain decoding gives.
- DeepSeek-V4.1-Flash drafts with the release's DSpark drafter (`--spec dspark`, 1 to 5 drafts kept
  while its confidence holds): three blocks that read the backbone's last three blocks' streams. Its
  verification rows are bit for bit plain decode rows. In beamster's STQ encoding, which the
  published artifact carries (3.58 GiB on the card), it decodes 1.28 to 2.07 times as fast on an
  RTX PRO 6000; on an RTX 4090, whose expert cache it shrinks, it decodes code and reasoning 1.19
  and 1.21 times as fast and other requests 0.85 to 1.02 times.
- Inkling 2 Mini drafts with the release's DSpark drafter (`--spec dspark`, 1 to 7 drafts), three
  non-causal blocks over the target's tapped states and a recurrent head that corrects the target
  head's logits; without `--spec` it drafts while the Engine serves one request at a time, 3 drafts
  a round adapting to their survival, and the output is plain decoding's. On an RTX 3090 it decodes
  greedy answers 1.14 to 1.41 times as fast and sampled ones 0.99 to 1.24 times; over two RTX
  3090s with `--tensor-parallel`, where it also drafts by default, 1.33 to 1.70 and 1.18 times.
- A DSpine drafter is an artifact of its own (`--spec dspine --draft-model PATH`): 1 to 15 drafts
  on Qwen3.5-core models and Qwen3.8-Flash-Next, 1 to 7 on Gemma 4, Flint, DeepSeek-V4.1 and
  Inkling 2.
  Tencent's drafter for Qwen3.8-27B, converted, decodes a code answer 3.08 times and a prose answer
  1.86 times as fast as plain decoding on an RTX 5090, where DFlash2 reaches 3.29 and 2.05
  ([measurements](docs/performance.md#dspine-on-qwen38-27b)).
- Flint, which has no drafter, DeepSeek-V4.1-Flash without `--spec` and Inkling 2 draft by context lookup
  (`--lookup-ngram N`, 1 to 7 drafts): what followed the last N tokens' earlier occurrence (the one
  the sequence was already copying while it still matches, else the newest), verified in one pass of
  decode rows.
- `--adaptive-mtp` picks each round's width from measured draft survival and round cost: an MTP
  round's, and on Qwen3.5-core models a DFlash, DFlash2 or DSpine round's (`--draft-tokens` or half).
- N-gram copy drafting beside the neural drafter (on with `--spec`) verifies up to 15 tokens copied
  from earlier prompt, tool-result or output text ([ngram copy proposals](docs/ngram.md)).

</details>

<details>
<summary><b>Context and memory</b> — ten KV formats, up to 1,048,576 tokens, a context cache with a disk tier</summary>

- Ten KV formats, from `bf16` to `rk2v4-e8` at 216 bytes per token and KV head; `rk8v4` is the
  all-round choice, `rk4v4` holds the native 262,144-token window of Qwen3.8-27B on a 24 GB card,
  and `bf16p` keeps BF16's bits in 784 bytes instead of 1,024
  ([context and memory](docs/cli.md#context-and-memory)).
- Up to 1,048,576 tokens of context, four times the native window, with plain RoPE or YaRN
  (`--rope-yarn`, for Qwen3.5, Qwen3.8-Flash-Next and Gemma 4; Flint's full-attention blocks and
  Inkling 2's attention carry no rotation and DeepSeek-V4.1's compressed blocks the release's own
  YaRN, so none of them takes scaling).
- A hybrid prefix cache by default, which shares content-addressed KV blocks and sparse state
  snapshots across requests on the device and in pinned host memory; or a checkpoint catalog
  (`--use-original-prefix-caching`) with an optional disk tier that survives restarts
  (`--disk-kv-path`, `--disk-kv-restore`) and endpoint and branch anchors that let an edited or
  regenerated turn resume where it left the conversation.
  Gemma 4, Flint, DeepSeek-V4.1, Inkling 2 and Flash-Next keep state images in pinned host memory
  with a disk tier, a prefix cache file and session slots of their own
  ([Serving](docs/serving.md#context-cache-of-the-other-families)).
- Precision trades that buy context: `--embedding-q4`, `--lm-head-q6`, `--gdn-state-fp16`
  ([quality trades](docs/maintainer/quality-trade-experiments.md)).
- A token embedding kept in mapped host memory, which frees its VRAM for context with no change to
  the output: the server's default for Qwen3.5-family models on Linux whose KV pool takes free
  memory and that run without drafting or with more than eight requests
  (`--embedding-residency auto`), or `host` explicitly, also for Qwen3.8-Flash-Next's family.

</details>

<details>
<summary><b>Serving</b> — OpenAI, Anthropic and llama.cpp APIs, typed decisions, model suspend, several models behind one server</summary>

- OpenAI Responses and Chat Completions, Anthropic Messages, llama.cpp's `/completion`,
  `/tokenize`, `/detokenize`, `/apply-template`, `/v1/rerank`, `/metrics`, `/slots` and `/props`,
  streaming, tool calls, structured output through xgrammar (`--structured-output`), token log
  probabilities and prompt grafts ([HTTP serving](docs/serving.md)).
- **Typed decisions.** `/v1/systemone` (TypeSafe's System One API, as llama.cpp, vLLM and Ollama
  serve it) and `/v1/decisions` (OpenAI's Decisions API) answer choice, yes/no and score questions
  about a state with the served chat model: one prompt per question, the answer read from the
  first token's exact label log probabilities, the state prefilled once and every question run
  after it as a branch of one read; up to 200 questions, 255 options, Runoff's order-independent
  choices, a conversation as the state, images and video as data URLs (with `--vision`), and a
  margin by which a client escalates near ties ([typed decisions](docs/serving.md#typed-decisions)).
- **Model suspend.** `--model-suspend` lets an idle server give its device memory back without
  exiting and take it again on the next request, retained conversations included. Ternary Bonsai 2
  27B on an RTX 3090: 7.9 GiB down to 0.3 GiB in 0.33 s, back in 1.1 s
  ([model suspend](docs/serving.md#model-suspend)).
- **Several models behind one server.** With `--models-dir` or a llama.cpp-style
  `--models-preset`, `ninfer-serve` is a router with llama.cpp's model API; with `--model-suspend` a
  model sleeps instead of unloading: two 27B models on one 24 GB RTX 3090 swap in 1.8 s instead of
  an 11.6 s cold load ([several models](docs/serving.md#several-models-router)).
- **Control vectors and direction LoRA adapters.** Qwen3.5-core models load llama.cpp control
  vectors and the rank-one LoRA adapters that abliteration tools write, such as AtomicChat's for
  Ternary Bonsai 2 27B; a request sets adapter scales through llama.cpp's `lora` field
  ([LoRA adapters and control vectors](docs/serving.md#lora-adapters-and-control-vectors)).
- `GET /stats` and a [monitoring dashboard](tools/monitor/README.md), request logs with rotation,
  and llama.cpp's WebUI, built into the Linux packages and the Docker images.
- **Built-in web monitor.** `GET /monitor` serves one static page -- live throughput, KV gauge,
  per-device GPU stats, request counters -- with no sidecar; its Recent requests and Model log
  cards come from the engine's request history over two key-gated routes
  ([Web monitor](docs/server-endpoints.md#web-monitor)).

</details>

<details>
<summary><b>Kernels and devices</b> — route profiles per card, pipeline stages, FP8 and NVFP4 tensor-core routes</summary>

- **Device route profiles.** Each card's measured profile picks the kernel route for every
  operation and width: built in for the cards in [supported GPUs](#supported-gpus), measured once
  at first start on any other ([device profiles](docs/device-profiles.md)).
- **Pipeline stages.** `--devices 0,1,...` splits the layers over up to eight GPUs on Linux, each
  stage owning its weights, KV and state; the cards may differ where the build runs on each, such as
  RTX 30 with RTX 40 cards on the `86` build ([pipeline stages](docs/maintainer/pipeline-stages.md)).
  `--tensor-parallel` divides every layer over the devices instead: each holds a share of the GDN
  heads, of the attention's KV heads with their cache and of the dense FFN rows or MoE experts in
  any weight format, sized to the card, and reads only those per token
  ([tensor parallelism](docs/maintainer/pipeline-stages.md#tensor-parallelism)), Qwen3.8-Flash-Next
  its GDN key heads, attention KV heads and routed experts. Gemma 4, Flint, DeepSeek-V4.1-Flash and
  Inkling 2 divide only their routed experts this way.
- FP8 A8 and NVFP4 W4A4 tensor-core routes on every `120a` build, an FP4 tensor-core prompt kernel
  for an NVFP4 KV cache, and programmatic dependent launches on Blackwell — **none of these are
  compiled on this Volta fork**; Volta runs its own QPN NVFP4 A16 GEMM family and emulated warp
  primitives instead.

</details>

## V100 open-source projects integrated

ninfer-volta is a Volta-only fork of ninfer-all whose defining work is integrating the V100
optimizations published on GitHub. This section lists, one by one, every GitHub project whose code
or techniques this fork integrates or adopts, what it contributes, and its integration status.
Ported code keeps the license and notices of its source project. The fork's own research record —
every candidate technique's origin, its TP2 verdict, the conflict-resolution policy and the honest
open questions — is
[`docs/maintainer/volta-integration-research.md`](docs/maintainer/volta-integration-research.md);
the broader survey of the V100 project pool (47 projects, with verification grades) is
[`docs/v100-decode-survey.md` of tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN/blob/master/docs/v100-decode-survey.md).

**Integration status.** The architecture reduction (sm_70-only build) is in place; the kernel and
engine integrations listed below are in progress, in the order of this table. This section is
updated as each lands. Techniques that change outputs (fast decode, long attention, the W16 rounding
chain) are integrated as default-off opt-in routes with an independent oracle at each route
boundary, per the repository's lossless-by-default rule.

| Project | What ninfer-volta integrates from it | Status |
|---|---|---|
| [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) (2×/4×V100 engine, fork of giocom/ninfer-3060X2) | The primary source. Gated-residual W16 kernels and their TP2 sibling (`gated_residual_w16{,_tp2}`), the Qwen4 DFlash2 drafter (companion, state/conv/selector ops, runtime draft selection), fused allreduce/RMSNorm/argmax packet epilogues over NVLink P2P, and the `volta_fast_decode`, long-attention, row-prefill and short-dense-attention profiles | Conversion toolchain ported ([`tools/convert/qwen4_35b_a3b/`](tools/convert/qwen4_35b_a3b/README.md), v2 producer); W16 TP2 kernel + headers ported and compile-verified with an eager FP64-oracle op test ([report](reports/2026-12-20-w16-tp2-port.md)), the W16 model itself is untested: its artifact is an NInfer v2 container, which this engine's v3/v4-only reader rejects, so no W16 model has been served on any host ([guide](docs/qwen4-35b-a3b.md#serving-the-w16-artifact)); DF2, fused collectives, engine wiring and the opt-in flags follow |
| [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) | The SM70 mechanisms v100xN already absorbed and ninfer-volta ports through it: the one-shot push allreduce collective (`custom_all_reduce.cuh`), NVFP4 QPN2/QPN4 batched activation supply, the GDN verify tile, and grouped long attention | In progress, with the v100xN kernels above |
| [haohervchb/sglang-V100](https://github.com/haohervchb/sglang-V100) | Upstream of the push collective 1Cat adapted; its QPN8 gate/up with split-KV FP8 route is the comparison baseline for the communication port | Reference for the collective port |
| [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) · [plus1998/Ninfer-V100-Duo](https://github.com/plus1998/Ninfer-V100-Duo) | The ninfer V100 branch lineage: v100xN combines this Volta implementation with the RTX 3060 TP2 path, and ninfer-all shares the same engine root | Lineage; route-table and QPN/MTP comparison reference |
| [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) | The original QPN2/QPN8 design (quadpair split-N, shape-specific split-K, independent accumulation chains) that the QPN family ninfer-volta keeps already reflects | Design origin; QPN routes kept from ninfer-all, shape-by-shape comparison continues |
| [xormal/V100-SM_70-Flash-Attn-2-v1](https://github.com/xormal/V100-SM_70-Flash-Attn-2-v1) (HOOLIGAN) | SM70 FlashAttention-style decode: simultaneous K/V load issue, GQA KV-head reuse, split-KV count and CTA scheduling, dequantization dependency chains | Design reference; candidate opt-in directions for the attention routes, no code ported yet |
| [kamilch1k/voltattn](https://github.com/kamilch1k/voltattn) | Sub-warp (8 lanes per position, 4 positions per warp) organization of quantized-KV decode on Volta | Design reference |
| [squibloads/vllm-pcie-allreduce](https://github.com/squibloads/vllm-pcie-allreduce) · [123123213weqw/dual-v100-llama.cpp](https://github.com/123123213weqw/dual-v100-llama.cpp) | PCIe P2P small-message routing, UVA staging fences and matched-precision dual-V100 round measurement | Reference for v100x2 hosts without NVLink; ninfer-all's tensor-parallel transports cover the engine side |

Notes on scope:

- The fork's foundation is ninfer-all (the [Neroued/ninfer](https://github.com/Neroued/ninfer)
  line): its QPN family, tensor-parallel transports, engine core and model families are kept; this
  fork removes every other architecture and adds the integrations above.
- The integration target is the **two-card (v100x2) NVLink host** first. Techniques that only
  qualify on four cards (the TP4 argmax packet, the rank-0 equal-column gather, the W16 TP4 packet
  path, the DF2 row-sharded draft MLP) are ported where their two-card sibling or an adapted form
  exists; the TP2 variants (640 KiB direct-P2P packet channels, `gated_residual_w16_tp2`,
  `allreduce_argmax_tp2`) take priority.
- The Qwen4-35B-A3B DFlash2 companion in v100xN qualifies on TP4; its v100x2 form is an adaptation
  task, tracked with the DF2 port above.
- Measurements quoted by the source projects were taken on their own hosts and artifacts; this
  fork re-measures at its claimed scope before adopting any of them as a default.

## Docker

**This fork publishes an `sm_70`-only Docker image** in two places: the GitHub Container Registry
(`ghcr.io/mizuno1982/ninfer-volta:sm70`, the rolling tag of the newest `sm_70` build) and the
release assets (the `v0.1.4` asset holds the 2026-12-23-19 build). The image is built from this
repository's `Dockerfile` with CUDA 12.8.1 and `sm_70` alone. The upstream
`ghcr.io/iamwavecut/ninfer-all` images are multi-architecture releases of NInfer-all, not of this
fork. Pull the registry image, load the release asset, or build it locally from this tree:

```bash
# the registry image
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

# the release asset
curl -L -O https://github.com/mizuno1982/ninfer-volta/releases/download/v0.1.4/ninfer-volta-sm70-v0.1.4.tar.gz
gunzip -c ninfer-volta-sm70-v0.1.4.tar.gz | docker load
docker images ninfer-volta:sm70

# or build it locally
docker build -t ninfer-volta . --build-arg ARCHS=70
```

The release carries the source of that version next to the image:
`ninfer-volta-source-v0.1.4.tar.gz` is the tree of the `v0.1.4` tag. The registry image is
published by [`.github/workflows/publish-volta-image.yml`](.github/workflows/publish-volta-image.yml),
which loads that release asset and pushes it, so the registry always holds the released bytes.

**The image carries no CUDA library.** The `sm_70` GEMM route calls cuBLAS
(`src/ops/linear/sm70/sm70_gemm.cu`), so an image that serves the model has to ship cuBLAS — and
the shared libraries hold the device code of every card CUDA 12 supports, `libcublasLt` alone
being 752 MB. The build therefore links the CUDA runtime and cuBLAS into the binary
(`NINFER_STATIC_CUDA_LIBS`, see [build options](docs/build-linux.md#build-options)) and keeps the
device code of `sm_70` alone, so the image holds no CUDA library at all and nothing of the 5.58 GB
CUDA runtime image is copied into it. The driver's `libcuda.so.1` comes from the host, as in every
CUDA image.

| | size |
|---|---|
| download (`docker save`, the release asset) | 331 MB |
| the files in the image | 594 MB |
| the engine binary | 436 MB, of which 271 MB is the `sm_70` cuBLAS device code |

`docker images` reports 931 MB for it: it counts the compressed layer blob and the unpacked
snapshot separately, so the number there is not what a host transfers. The same image with the
shared cuBLAS (`libcublas` and `libcublasLt` copied in, 868 MB) was 1.17 GB unpacked and 767 MB to
download, and measured at the same speed on the same workload.

**Building it** is one `docker build`; the engine's compile and link are the long pole.

| | time |
|---|---|
| cold (no ccache) | about 42 min |
| warm (ccache populated) | about 7 min |

The build keeps its object files in a BuildKit cache mount and deletes the build trees of earlier
configurations, so a rebuild does not pile them up.

The image serves the [web monitor](docs/server-endpoints.md#web-monitor) at `/monitor`: one static
page whose gauge cards are parsed client-side from the engine's own `/metrics` and whose Recent
requests and Model log cards the engine serves from its request history. It asks for the API key on
its first screen, because `/metrics` and the history routes are behind the same bearer key the API
uses.

The host needs a compatible NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The container's `serve`, `run`, `perplexity` and `calibrate` commands, its `/models`, `/cache` and
`/grafts` volumes and its `/opt/ninfer/configs` files are as in the upstream image guide; only the
embedded architecture set differs (`sm_70` alone). This repository's `compose.yaml` starts the
registry `sm_70` image (`NINFER_IMAGE` overrides its name), and its `w16` profile serves the W16
artifact ([guide](docs/qwen4-35b-a3b.md#serving-the-w16-artifact)).

## Building

This fork builds **one architecture, `sm_70`** (Tesla V100), with CUDA 12.8 or 12.9 only — the
CUDA 13.x toolchains carry no `sm_70` target.

```bash
scripts/fetch-media-sources.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate
```

The first command downloads the FFmpeg and dav1d releases that a Linux build compiles in. Passing any
other `-DCMAKE_CUDA_ARCHITECTURES` value, or a list of them, is not supported here: the other
architectures' kernels are not part of this fork's source. Compilation needs no GPU; running the
binaries needs a Tesla V100.

### Version and build identity

The version lives in [`VERSION`](VERSION) (`version`, `changes`, `last_change`) and is baked into
the binaries at configure time: `ninfer-serve --version` and the startup log print
`Ninfer-volta v0.1.4 build <date>-<N>`, where `<date>-<N>` is the build stamp derived from
`last_change` and `changes`. After **every** change batch, run:

```bash
./scripts/volta-bump-version.sh
```

It increments `changes` and refreshes `last_change`; reconfigure to pick up the new stamp. The
version stays `v0.1.4` unless a release decision bumps it. This replaces upstream's
`git describe`-based stamp, which this long-lived working tree does not carry.

<details>
<summary><b>Toolchains and guides</b> — CUDA versions, build options, tests</summary>

`70` needs CUDA 12.8 or 12.9; the upstream `120a`/`mma.sync` ternary path and the FP8/NVFP4
tensor-core routes are not compiled here. The [Linux](docs/build-linux.md)
and [Windows](docs/build-windows.md) guides cover dependencies, the opt-in build options and the
launcher scripts; [tests](tests/README.md) and [benchmarks](bench/README.md) have their own guides.

</details>

## License

Apache-2.0, as upstream. The Bonsai artifacts' weights come from PrismML, ProCreations and Qwen,
all Apache-2.0; their cards list the notices. The Qwen3.8-Flash-Next artifacts carry the Qwen
Community License 1.0 of their model.

Code ported from the V100 projects listed in
[V100 open-source projects integrated](#v100-open-source-projects-integrated) keeps the license
and notices of its source project — for example `dnv2003/v100-skinny` (MIT), from which the QPN
quadpair-split-N design originates. Each ported file carries its upstream attribution; the fork's
own additions are Apache-2.0.
