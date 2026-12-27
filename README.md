# NInfer-volta

**NInfer-volta** is a Volta-focused fork of [NInfer-all](https://github.com/iamwavecut/ninfer-all),
a C++/CUDA inference engine with OpenAI-, Anthropic- and llama.cpp-compatible HTTP APIs.
This fork is trimmed to a single architecture — **sm_70 (Tesla V100)** — and centered on
**Qwen4** models.

- **Volta only.** The upstream Pascal → Blackwell matrix is cut back to `sm_70`: one architecture, one build.
- **Qwen4 first.** Tuned around Qwen4-35B-A3B — NVFP4 / IQ4 weights, MTP drafting and the vision tower.
- **Monitor panel + host telemetry.** The server ships a `/monitor` page and host-level metrics out of the box.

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
upstream and folds in changes that suit a Volta-only, Qwen4-focused build. Fork releases are tagged
`vX.Y.Z` in this repository; see [CHANGELOG](./CHANGELOG).