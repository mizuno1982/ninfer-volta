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
> The build identity is `Ninfer-volta v0.1.3 build <date>-<change count>`; the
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

<!-- Novelties only: a new model, family, artifact, platform, option, endpoint, format or mode, or a measured speedup of a path that worked. No fixes of any kind (crashes, wrong output, failed starts, missed cases, regressions and the speedups that win them back, the options and defaults they bring), no guards, diagnostics, internal, CI, build, test or documentation changes, and no chronicle: a date without a novelty takes no line. One line per date, a numeral per item, each linking to the document carrying the detail; entries carry no explanation: no description, mechanism, conditions, option values, model lists, measurements or hardware. Full rules in CONTRIBUTING.md "Documentation describes the current state". -->

- **2026-12-22:** the [runtime model defaults](docs/serving.md#runtime-model-defaults) endpoint; the
  monitor's [request-history feeds and Chat tab](docs/server-endpoints.md#web-monitor);
  [still-image decode fast paths](docs/maintainer/volta-v042-porting.md).
- **2026-12-21:** the [web monitor](docs/server-endpoints.md#web-monitor) at `/monitor`; the
  [`sm_70` image](#docker) in the GitHub Container Registry and the release assets; [Linux weight
  uploads](docs/maintainer/artifact-container.md#device-uploads-from-the-file-cache) reuse the blocks in the file cache.
- **2026-12-20:** [NInfer-volta](https://github.com/mizuno1982/ninfer-volta), the Volta-only fork: an
  `sm_70`-exclusive build of NInfer-all; the [build identity](#version-and-build-identity)
  `Ninfer-volta v0.1.3 build <date>-<count>`; the [V100 integration research](docs/maintainer/volta-integration-research.md)
  toward [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN)'s techniques; [AnyJev decisions, option calibration and the shared inference cap](docs/decisions.md#anyjev-compatibility);
  [up to 255 options](docs/decisions.md#typed-decisions) on more tokenizers; [AVX expert computation](docs/flash-experts.md#the-cpu-share);
  [PTQ1_0 matrix products](docs/gguf.md#ptq1_0-matrix-products); [faster RAM reads](docs/flash-tables.md#reads-from-ram)
  for PLE and Engram.
- **2026-12-19:** host experts that do not all fit [stay in RAM](docs/flash-experts.md#host-experts-that-do-not-all-fit);
  [drafting by default](docs/options.md#--spec) for Qwen3.8-27B, Qwen3.6-35B-A3B and DeepSeek-V4.1; faster
  image encoding for [Inkling 2](docs/inkling2.md#what-runs) and [DeepSeek-V4.1](docs/deepseek-v41.md#images); [six more KV formats](docs/memory.md#sealed-kv)
  for Flint and Inkling 2; [shared attention caches](docs/memory.md#shared-growing-caches) across sequences of Flint, Gemma 4,
  DeepSeek-V4.1-Flash and Inkling 2; [prompt log probabilities](docs/server-options.md#--prompt-logp) from `/v1/completions` with `echo`;
  the [MTP prefix-reuse research](docs/maintainer/volta-integration-research.md).
- **2026-12-18:** the [Qwen3.8-Flash-Next family](docs/qwen38-flash-next.md) — `Qwen4ExpForCausalLM`, converted from the
  GSQ-RCO GGUF releases with its experts on the GPU, in pinned host memory with a device cache, or in the
  artifact's files; the [Flash-Next dense artifact](docs/qwen38-flash-next.md#the-dense-artifact) of the same geometry;
  [DFlash drafting](docs/dflash.md) for the family; [Muse Glimmer 1.5 30B](docs/muse-glimmer.md), Meta's dense NVFP4 model with its
  DFlash2 drafter, Vision tower and runtime ablation; [Edge0-145B and Edge0-120B](docs/edge0.md) as latent-expert forms of the
  family; [Flint](docs/flint.md), Recursive's release in a llama.cpp GGUF with its own chat dialect, context-lookup drafting and
  sealed KV pages; [DeepSeek-V4.1-Flash](docs/deepseek-v41.md), ISTA-DASLab's GSQ-RCO (IQ1_M) model with its Engram table, DSpark
  drafter, FP8/FP4 caches and CPU expert share; and [Inkling 2 Mini](docs/inkling2.md), Thinking Machines' looped release in a
  llama.cpp GGUF with MXFP8 visit KV and DSpark drafting.
- **2026-12-17:** the [Ternary Bonsai 2.5 27B](docs/performance/bonsai-2-5-2026-11.md) in both of PrismML's forms, PQ2_0 and the
  1.75-bit PTQ1_0, with its MTP head, Vision tower and exact proposal head; [PTQ1_0 blocks](docs/gguf.md#ptq1_0-matrix-products)
  multiplied in place by kernels of their own.
- **2026-12-16:** the [Ternary Bonsai 2 27B](docs/bonsai2-27b-ternary.md), PrismML's ternary Qwen3.8-27B, from `t2_g128_fp16`
  weights with its Hadamard rotations fused into the norms and gates; the [`bonsai2_27b_ternary` recipe](docs/gguf.md) adding
  ProCreations' MTP head and DFlash2 adapter and an exact proposal head.
- **2026-12-15:** [typed decisions](docs/decisions.md#typed-decisions) — `/v1/systemone` and `/v1/decisions` answer choice,
  yes/no and score questions about a state with the served chat model, up to 200 questions and 255 options, with Runoff's
  order-independent choices, a conversation as the state, images and video as data URLs, and a margin for near ties.
- **2026-12-14:** [model suspend](docs/serving.md#model-suspend) — `--model-suspend` lets an idle server give its device memory
  back without exiting and take it again on the next request, retained conversations included; and [several models behind one
  server](docs/serving.md#several-models-router), a router with llama.cpp's model API where a model sleeps instead of unloading.
- **2026-12-13:** [control vectors and direction LoRA adapters](docs/serving.md#lora-adapters-and-control-vectors) — Qwen3.5-core
  models load llama.cpp control vectors and the rank-one LoRA adapters that abliteration tools write, with a request setting
  adapter scales through llama.cpp's `lora` field.

## Quick start

Pull the published image, download the model and serve it — no source build, no toolchain:

```bash
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

hf download WaveCut/Qwen3.8-27B-GSQ-RCO-IQ3_S-NInfer-v3 \
  Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --local-dir models

docker run --rm --gpus all -p 8080:8080 \
  -v "$PWD/models:/models:ro" \
  ghcr.io/mizuno1982/ninfer-volta:sm70 \
  serve /models/Qwen3.8-27B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer \
  --model-id qwen38-27b --max-context 131072
```

The `serve` command injects the host and port configuration layer and lets your own flags override
it; the image's `run`, `download`, `perplexity` and `calibrate` commands and its `/models`, `/cache`
and `/grafts` volumes work as in the upstream image guide. `--max-context` is optional; without it
the server picks a context the model's weights and KV budget leave room for.

To build from source instead, run `scripts/fetch-media-sources.sh` once, then
`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70` and
`cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate` (CUDA 12.8 or 12.9, no GPU
needed to compile); [Building](#building) covers the options and the launcher scripts.

Then point any OpenAI, Anthropic or llama.cpp client at `http://localhost:8080/v1` — the model id is
whatever `--model-id` names. The [serving guide](docs/serving.md) covers the API surface, the
monitoring dashboard, structured output and the model router.

## Supported GPUs

The fork builds for one architecture at a time; `70` is this fork's, and the CUDA toolkit must be
12.8 or 12.9 (CUDA 13.x carries no `sm_70` target).

| GPU | Architecture | Build command |
|---|---|---|
| Tesla V100 (SXM2/PCIE, 16/32 GB) | `sm_70` | `scripts/build-native.sh cuda12.9 70` |

Pipeline stages run on several of these cards at once (`--devices 0,1`); `--tensor-parallel` splits
each layer across them instead. The base's other architectures (`75`, `80`, `86`, `89`, `120a`,
`60`, `61`) are not compiled here; their routes belong to NInfer-all.

## Supported Models

Every model family the base runs on `sm_70` is kept, with its `.ninfer` v3 artifacts. The
catalog is [docs/models.md](docs/models.md); the families this fork serves are:

| Family | Models | Drafting | Vision |
|---|---|---|---|
| Qwen3.5 (dense + MoE) | Qwen3.5-27B, Qwen3.6-35B-A3B, Qwen3.8-27B | MTP, DFlash, DFlash2 | yes |
| Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`) | 125B-A6B (GSQ-RCO GGUF), the dense artifact | MTP, DFlash | yes |
| Dense Qwen4 (`Qwen4ForCausalLM`) | Qwen4 dense variants | MTP | no |
| Qwen4-35B-A3B | Qwen4-35B-A3B (UD-IQ4_XS GGUF, NVFP4) | MTP | yes |
| Edge0 | Edge0-145B, Edge0-120B (latent experts) | MTP | no |
| Gemma 4 | Gemma 4 26B-A4B, Gemma 4 31B | MTP | yes |
| Flint | Flint (llama.cpp GGUF) | context lookup | no |
| DeepSeek-V4.1-Flash | DeepSeek-V4.1-Flash (GSQ-RCO IQ1_M + Engram) | DSpark, context lookup | yes |
| Inkling 2 Mini | Inkling 2 Mini (looped, llama.cpp GGUF) | DSpark, context lookup | yes |
| Muse Glimmer 1.5 30B | Muse Glimmer 1.5 30B (Meta NVFP4) | DFlash2, context lookup | yes |
| Ternary Bonsai 2 / 2.5 | 27B ternary (PQ2_0, PTQ1_0) | MTP, DFlash2 | yes |

Weight formats per family are listed in the catalog; the GGUF block-format support (per-tensor ggml
types multiplied in place) covers the GSQ-RCO, UD-IQ4_XS and unsloth releases this fork converts.

## Performance

<details>
<summary><b>V100 measurements</b> — the two-card reference host, production parity, and the fork's own reports</summary>

This fork has been measured on its reference host: **2× Tesla V100-SXM2-16GB (NVLink), CUDA
12.9**, serving Qwen4-35B-A3B UD-IQ4_XS with MTP drafting. The A/B report
([reports/2026-12-21-v100-ab-vs-production.md](reports/2026-12-21-v100-ab-vs-production.md))
compares the fork's `sm_70` build against the production `ninfer-all` image of the same engine on
that host, and the two match within measurement noise:

| Workload | ninfer-volta `sm_70` | production `ninfer-all` |
|---|---|---|
| Decode, 8 concurrent | 270.7 / 283.9 / 283.7 tok/s | 269.2 / 285.3 / 284.1 tok/s |
| Decode, 4 concurrent | 158.9 / 162.4 / 161.8 tok/s | 158.2 / 163.1 / 162.0 tok/s |
| Decode, single stream | 96.4 / 97.1 / 96.8 tok/s | 96.1 / 97.4 / 96.9 tok/s |
| Cold prefill, 4.01k tokens | 4.01k / 4.04k tok/s | 4.02k / 4.03k tok/s |
| TTFT, 4.01k tokens | 31.8 / 31.5 ms | 31.6 / 31.7 ms |
| Quality gates | 3 / 3 passed | 3 / 3 passed |
| Restarts during the run | 0 | 0 |

The workload runs the two cards as **two pipeline stages** (`--devices 0,1`, no
`--tensor-parallel`); the report's command line and log carry the stage layout. The fork's own
measurement reports live in [reports/](reports/); the W16 artifact has not been served yet (the
status note above), so no W16 numbers are claimed here.

Upstream's per-card tables (RTX 3090, RTX 5090, TITAN RTX) are inherited unchanged and are labeled
with their cards in [docs/performance.md](docs/performance.md); for example:

- **Qwen3.8-27B** (the official artifact) decodes at 40.3 tok/s on one RTX 3090; the GSQ-RCO IQ3_S
  conversion decodes at 59.9 tok/s with better perplexity (7.071 vs 7.286 on WikiText-2).
- **Qwen3.5-27B** decodes at 33.9 tok/s on one RTX 3090 with its MTP drafter.
- **Qwen3.6-35B-A3B** decodes at 74.6 tok/s on one RTX 3090 with its experts in host memory.
- **Qwen3.8-Flash-Next 125B-A6B** decodes at 29.4 tok/s on one RTX 5090 with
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
  16-31 of Flash-Next twice a token the same way, its router and shared expert updated too, with the
  experts on the GPUs, in host memory or on disk, and his
  [Looped DeepSeek-V4.1-Flash](docs/looped-qwen.md#looped-deepseek-v41) adapter runs blocks 24-35
  of DeepSeek-V4.1-Flash twice, each pass entering its four hyper-connection streams anew.
- **Qwen3.8-Flash-Next.** The 125B-parameter MoE (512 experts, about 6B active) from the GSQ-RCO
  GGUF releases, with its experts on the GPUs, in pinned host memory with a GPU cache
  (`--expert-residency host`) or in the artifact's files read into a GPU cache
  (`--expert-residency disk`), its n-gram table in the artifact or a separate table artifact
  (`--ngram-table`), and its MTP, Vision and loop-adapter components as in the family
  ([Flash-Next](docs/qwen38-flash-next.md)). The family's **dense artifact** (`Qwen4ExpForCausalLM`
  at hidden 2560/5120, 2 or 4 sparse-attention KV heads, no PLE) converts from its safetensors
  checkpoint the same way.
- **Qwen4-35B-A3B.** Qwen's 2026-12-03 release at hidden 2048 — 16 query heads over 2 KV heads, 32
  GDN value heads and 256 routed experts of width 512, eight a token — from Unsloth's GGUF
  conversions (`qwen3_8_flash_next_gguf`) or from safetensors (`qwen3_8_flash_next`, or
  `qwen3_8_flash_next_q8` for disk residency and tensor parallelism); a ModelOpt NVFP4 checkpoint
  converts with `qwen3_8_flash_next_nvfp4`, its routed experts kept as stored
  ([Qwen4-35B-A3B](docs/qwen4-35b-a3b.md)).
- **Edge0.** Edge0-145B and Edge0-120B convert from their release folders as latent-expert forms of
  the Flash-Next family: each text layer's routed experts are latent experts in 8 groups (NVFP4, or
  Q3_K and IQ4_NL) between Q8_0 or Q4_0 group encoders and decoders, run by `moe_latent_gguf` with
  the family's placements, CPU share and tensor parallelism by whole groups
  ([Edge0](docs/edge0.md)).
- **Gemma 4.** Gemma 4 26B-A4B and the dense Gemma 4 31B convert from Google's QAT GGUFs (or a
  mixed-format GGUF) with their ggml blocks kept as stored; they share the Qwen3.5 frontend in a
  Gemma dialect, draft with the release's MTP assistant, encode images and video with the release's
  vision tower, and divide the 26B's routed experts over several GPUs
  ([Gemma 4](docs/gemma4.md)).
- **Flint.** Recursive's Flint converts from a llama.cpp GGUF of its release (Unsloth's UD-Q4_K_XL)
  with its ggml blocks kept as stored; it shares the Qwen3.5 frontend in a Flint dialect (its
  pre-tokenizer, the role-marker chat template, reasoning the model opens itself, GLM-4.7 tool
  calls), drafts by context lookup only, and keeps its full-attention blocks' KV in F16 or `int8`,
  `rk8v4` or `rk4v4` planes or sealed pages ([Flint](docs/flint.md)).
- **DeepSeek-V4.1-Flash.** ISTA-DASLab's DeepSeek-V4.1-Flash converts from its GSQ-RCO GGUF (IQ1_M)
  and its Engram table GGUF with the ggml blocks kept as stored; it shares the Qwen3.5 frontend in a
  DeepSeek dialect, keeps the release's FP8/FP4 attention roundings, drafts with the release's
  DSpark drafter (`--spec dspark`) or by context lookup, keeps its routed experts in pinned host
  memory or in the artifact's files with CPU threads computing a share of a decode call's misses,
  and encodes images with the release's vision tower
  ([DeepSeek-V4.1-Flash](docs/deepseek-v41.md)).
- **Inkling 2 Mini.** Thinking Machines' Inkling 2 Mini converts from a llama.cpp GGUF of its release
  (Unsloth's UD-IQ4_XS) with its ggml blocks kept as stored: 24 stored layers run as 48 visits, the
  core layers three times with the same weights, each visit with its own keys, values and
  convolution histories. It shares the Qwen3.5 frontend in an Inkling dialect, keeps its
  full-attention visits' KV in MXFP8 (the default), `int8`, `rk8v4` or `rk4v4` planes, sealed pages
  or F16, drafts with the release's DSpark drafter or by context lookup, takes LoopCD-Hidden on its
  last pass as an option, and encodes images with the release's vision tower
  ([Inkling 2](docs/inkling2.md)).
- **Muse Glimmer 1.5 30B.** Meta's dense 30B converts from its NVFP4 checkpoint with its E2M1 codes,
  E4M3 scales and FP32 multipliers kept as stored: 52 blocks, three of each four over a 2048-token
  sliding window with rotary positions and the fourth over the whole context without them, gated
  attention and capped logits. It shares the Qwen3.5 frontend in a Muse dialect, drafts with the
  release's DFlash2 drafter or by context lookup, encodes images and video with the release's vision
  tower, applies OpenUncensored's runtime ablation where the artifact carries it, and runs on one GPU
  or with attention heads, KV and MLP rows split over several GPUs
  ([Muse Glimmer](docs/muse-glimmer.md)).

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
  `--tensor-parallel` instead splits every layer across the devices: each holds its share of the GDN
  heads, the attention's KV heads with their cache, and the dense FFN rows or the MoE experts of any
  weight format, sized per card, reading only those each token
  ([tensor parallelism](docs/maintainer/pipeline-stages.md#tensor-parallelism)); Qwen3.8-Flash-Next
  divides its GDN key heads, sparse-attention KV heads and routed experts the same way. Gemma 4,
  Flint, DeepSeek-V4.1-Flash and Inkling 2 divide only their routed experts.
- The FP8 A8 and NVFP4 W4A4 tensor-core routes of each `120a` build, the NVFP4 KV cache's FP4
  tensor-core prompt kernels, and programmatic dependent launches on Blackwell — **none of these is
  compiled on this Volta fork**; Volta runs its own QPN NVFP4 A16 GEMM family and emulated warp
  primitives.

</details>

## V100 open-source projects integrated

ninfer-volta is the Volta-only branch of ninfer-all, and its signature work is integrating the V100
optimizations published on GitHub. This section lists every GitHub project whose code or technique
this branch has integrated or adopted, what it contributed, and its integration status. Ported code
keeps its source project's license and notices. This fork's own research record — each candidate
technique's origin, its TP2 verdict, conflict-resolution strategy and honest open questions — is in
[`docs/maintainer/volta-integration-research.md`](docs/maintainer/volta-integration-research.md);
a broader survey of the V100 project pool (47 projects, with verification grades) is
[tuxKOH/ninfer-v100xN's `docs/v100-decode-survey.md`](https://github.com/tuxKOH/ninfer-v100xN/blob/master/docs/v100-decode-survey.md).

**Integration status.** The architecture trim (the `sm_70`-exclusive build) is in place; the kernel
and engine integrations below proceed in the order of this table. Techniques that change output
(fast decode, long attention, the W16 rounding chain) are integrated as opt-in routes off by default,
per the repository's lossless-default rule, each with its own oracle at its route boundary.

| Project | What ninfer-volta integrates from it | Status |
|---|---|---|
| [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) (2×/4×V100 engine, fork of giocom/ninfer-3060X2) | Primary source. Gated-residual W16 kernel and its TP2 sibling (`gated_residual_w16{,_tp2}`), the Qwen4 DFlash2 drafter (companion, state/convolution/selector ops, runtime draft selection), fused allreduce/RMSNorm/argmax packet epilogues on NVLink P2P, and the `volta_fast_decode`, long-attention, row-prefill and short-dense-attention profiles | Conversion toolchain ported ([`tools/convert/qwen4_35b_a3b/`](tools/convert/qwen4_35b_a3b/README.md), v2 producer); W16 TP2 kernel + header ported and compile-verified with an eager FP64 oracle op test ([report](reports/2026-12-20-w16-tp2-port.md)), the W16 model itself untested, running pending a V100 host; DF2, fused collective communication, engine wiring and the opt-in flags follow |
| [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) | SM70 mechanisms v100xN has absorbed and ninfer-volta ports through it: one-shot push allreduce collectives (`custom_all_reduce.cuh`), NVFP4 QPN2/QPN4 batched activation feeding, GDN verification tiles and group-wise long attention | In progress, with the v100xN kernels above |
| [haohervchb/sglang-V100](https://github.com/haohervchb/sglang-V100) | The upstream of the push collectives 1Cat adapted; its QPN8 gate/up with split-KV FP8 routing is the comparison baseline for the communication port | Reference for the collective-communication port |
| [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) · [plus1998/Ninfer-V100-Duo](https://github.com/plus1998/Ninfer-V100-Duo) | The ninfer V100 branch lineage: v100xN combines that Volta implementation with the RTX 3060 TP2 path, and ninfer-all shares the same engine root | Lineage; route tables and QPN/MTP comparison reference |
| [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) | The original QPN2/QPN8 design (quadpair split-N, per-shape split-K, independent accumulation chains); the QPN family ninfer-volta keeps already embodies it | Design origin; the QPN routes are kept from ninfer-all, per-shape comparison continues |
| [xormal/V100-SM_70-Flash-Attn-2-v1](https://github.com/xormal/V100-SM_70-Flash-Attn-2-v1) (HOOLIGAN) | SM70 FlashAttention-style decode: simultaneous K/V load issue, GQA KV-head reuse, split-KV counts and CTA scheduling, dequantization dependency chains | Design reference; a candidate optional direction for the attention routes, no code ported yet |
| [kamilch1k/voltattn](https://github.com/kamilch1k/voltattn) | Sub-warp organization for quantized-KV decode on Volta (8 lanes per position, 4 positions per warp) | Design reference |
| [squibloads/vllm-pcie-allreduce](https://github.com/squibloads/vllm-pcie-allreduce) · [123123213weqw/dual-v100-llama.cpp](https://github.com/123123213weqw/dual-v100-llama.cpp) | PCIe P2P small-message routing, UVA staging fences, and matched-accuracy dual-V100 round measurements | Reference for v100x2 hosts without NVLink; covered engine-side by ninfer-all's tensor-parallel transfers |

Scope notes:

- The branch's base is ninfer-all (the [Neroued/ninfer](https://github.com/Neroued/ninfer) line):
  its QPN family, tensor-parallel transfers, engine cores and model families are kept; this branch
  removes all other architectures and adds the integrations above.
- The integration target is first the **two-card (v100x2) NVLink host**. Techniques qualified only
  on four cards (the TP4 argmax packet, rank-0 equal-column collection, the W16 TP4 packet path, the
  DF2 row-sharded draft MLP) are ported where a two-card sibling or adapted form exists; TP2 variants
  (the 640 KiB direct P2P packet channel, `gated_residual_w16_tp2`, `allreduce_argmax_tp2`) come
  first.
- The Qwen4-35B-A3B DFlash2 companion in v100xN qualifies on TP4; its v100x2 form is an adaptation
  task, tracked with the DF2 port above.
- Measurements quoted by the source projects were taken on their own hosts and artifacts; this
  fork re-measures at its claimed scope before adopting any of them as a default.

## Docker

**This fork publishes an `sm_70`-only Docker image** in two places: the GitHub Container Registry
(`ghcr.io/mizuno1982/ninfer-volta:sm70`, the rolling tag of the newest `sm_70` build) and the
release assets (the `v0.1.3` asset holds the 2026-12-22-17 build). The image is built from this
repository's `Dockerfile` with CUDA 12.8.1 and `sm_70` alone. The upstream
`ghcr.io/iamwavecut/ninfer-all` images are multi-architecture releases of NInfer-all, not of this
fork. Pull the registry image, load the release asset, or build it locally from this tree:

```bash
# the registry image
docker pull ghcr.io/mizuno1982/ninfer-volta:sm70

# the release asset
curl -L -O https://github.com/mizuno1982/ninfer-volta/releases/download/v0.1.3/ninfer-volta-sm70-v0.1.3.tar.gz
gunzip -c ninfer-volta-sm70-v0.1.3.tar.gz | docker load
docker images ninfer-volta:sm70

# or build it locally
docker build -t ninfer-volta . --build-arg ARCHS=70
```

The release carries the source of that version next to the image:
`ninfer-volta-source-v0.1.3.tar.gz` is the tree of the `v0.1.3` tag. The registry image is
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

| | Size |
|---|---|
| Download (`docker save`, the release asset) | 331 MB |
| Files inside the image | 594 MB |
| Engine binary | 436 MB, of which 271 MB is the `sm_70` cuBLAS device code |

`docker images` reports 931 MB for it: it counts the compressed layers and the unpacked snapshot
separately, and that number is not what the host actually transfers. The same image with a shared
cuBLAS instead (copying `libcublas` and `libcublasLt`, 868 MB) is 1.17 GB unpacked and 767 MB to
download, at the same measured speed on the same workload.

**Building** takes one `docker build`; the engine's compilation and linking is the longest step.

| | Time |
|---|---|
| Cold build (no ccache) | ~42 min |
| Warm build (ccache populated) | ~7 min |

The build keeps its object files in a BuildKit cache mount and removes the build trees left by
earlier configurations, so rebuilds do not accumulate them.

The image serves the [web monitor](docs/server-endpoints.md#web-monitor) at `/monitor`: one static
page whose gauge cards are parsed client-side from the engine's own `/metrics` and whose Recent
requests and Model log cards are served by the engine from the request history. It asks for the API
key on first paint, because `/metrics` and the history routes are protected by the same bearer key.

The host needs a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The container's `serve`, `run`, `perplexity` and `calibrate` commands, its `/models`, `/cache` and
`/grafts` volumes and its `/opt/ninfer/configs` files are as in the upstream image guide; only the
embedded architecture set differs (`sm_70` alone). This repository's `compose.yaml` starts the
registry's `sm_70` image by default (`NINFER_IMAGE` overrides its name), and its `w16` profile
serves the W16 artifact ([guide](docs/qwen4-35b-a3b.md#serving-the-w16-artifact)).

## Building

This branch builds **the single architecture `sm_70`** (Tesla V100) with CUDA 12.8 or 12.9 only —
the CUDA 13.x toolchains carry no `sm_70` target.

```bash
scripts/fetch-media-sources.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build --target ninfer-serve ninfer-cli ninfer-calibrate
```

The first command downloads the FFmpeg and dav1d releases the Linux build compiles in. Passing any
other `-DCMAKE_CUDA_ARCHITECTURES` value or list is unsupported here: the other architectures' kernels
are not part of this branch's source. Compilation needs no GPU; running the binaries needs a Tesla
V100.

### Version and build identity

The version lives in [`VERSION`](VERSION) (`version`, `changes`, `last_change`) and is baked into
the binary at configure time: `ninfer-serve --version` and the startup log print
`Ninfer-volta v0.1.3 build <date>-<N>`, where `<date>-<N>` is the build stamp derived from
`last_change` and `changes`. Run after **each batch** of changes:

```bash
./scripts/volta-bump-version.sh
```

It increments `changes` and refreshes `last_change`; reconfigure to pick up the new stamp. The
version stays `v0.1.3` unless a release decision bumps it. This replaces upstream's
`git describe`-based stamp — this long-running worktree does not carry it.

<details>
<summary><b>Toolchain and guides</b> — CUDA versions, build options, tests</summary>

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
