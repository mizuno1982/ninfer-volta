# NInfer-volta

English ｜ [中文](README.zh-CN.md)

A **Volta-only** fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all): the same from-scratch
C++/CUDA inference engine with OpenAI-, Anthropic- and llama.cpp-compatible HTTP APIs, trimmed to
NVIDIA **Tesla V100 (sm_70)** and built for the two-card reference host — 2× V100-SXM2-16GB over
NVLink with tensor parallelism 2.

## What sets this fork apart

- **Volta only.** Upstream's Pascal → Blackwell matrix is cut back to `sm_70`: one architecture, one build.
- **Qwen4 first.** Optimized around Qwen4-35B-A3B — NVFP4 / IQ4 weights, MTP drafting and the vision tower.
- **Monitor panel + host telemetry.** The server ships a `/monitor` page and host-level metrics out of the box.
- **Volta techniques.** Opt-in paths integrated from [tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) —
  W16 hyper-connections, fast NVFP4 decode, INT8 long attention, fused allreduce epilogues and MTP
  prefix reuse. Each origin is traced and graded, and every path is off by default.

## Models

It keeps the base's `sm_70` model families and their `.ninfer` v3 artifacts — Qwen3.5 (0.8B up),
Qwen3.8-Flash-Next, dense Qwen4, Qwen4-35B-A3B, Edge0, Gemma 4, Flint, DeepSeek-V4.1-Flash,
Inkling 2 Mini and Ternary Bonsai 2 / 2.5 — served from one or two V100s on Linux.

## Quick start

Serve a Qwen4 artifact from the published image:

```bash
docker run --rm --gpus all -p 8080:8080 --ulimit memlock=-1 \
  -v "$PWD/models:/models" \
  ghcr.io/mizuno1982/ninfer-volta:v0.1.5 \
  serve /models/Qwen4-35B-A3B-UD-IQ4_XS.ninfer --host 0.0.0.0 --port 8080
```

Open the monitor at `http://localhost:8080/monitor`, or send a chat request:

```bash
curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-IQ4_XS","messages":[{"role":"user","content":"Hello"}]}'
```

## Upstream

Built from [NInfer-all](https://github.com/iamwavecut/ninfer-all), Apache-2.0. This fork tracks
upstream and folds in changes that suit a Volta-only, Qwen4-focused build; it continues the
NInfer-3090 line to [NInfer](https://github.com/Neroued/ninfer). Fork releases are tagged `vX.Y.Z`
in this repository — see [CHANGELOG](./CHANGELOG).