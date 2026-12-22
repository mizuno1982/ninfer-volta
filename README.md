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

<!-- Novelties only: a new model, family, artifact, platform, option, endpoint, format or mode, or a measured speedup of a path that worked. No fixes of any kind (crashes, wrong output, failed starts, missed cases, regressions and the speedups that win them back, the options and defaults they bring), no guards, diagnostics, internal, CI, build, test or documentation changes, and no chronicle: a date without a novelty gets no line. One line per date, a few words per item, each linked to the document with its details; the item explains nothing: no descriptions, mechanisms, conditions, option values, model lists, measurements or hardware. Full rule: CONTRIBUTING.md, "Documentation describes the current state". -->
