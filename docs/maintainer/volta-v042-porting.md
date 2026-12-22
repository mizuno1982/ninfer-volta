# Porting the upstream v0.4.2 serving features: runtime model defaults and media decode

Two features of the upstream v0.4.2 product were ported into this fork on 2026-12-22. The
upstream v0.4.2 source is not in this repository's history (`git log -S NINFER_LAUNCHER_TOKEN --all`
is empty): the feature exists only in the released v0.4.2 tree, so this fork now owns the copy
and there is no upstream fix to pull for it.

| Package | What it is | Upstream source |
|---|---|---|
| P3 | `POST /ninfer/model/defaults`: the launcher's control plane, which replaces the mutable serving defaults of later requests without a restart | `src/serve/http_server.cpp`, `src/serve/http_server.h` of the v0.4.2 tree |
| P4 | The media decode fast paths: a still image skips the stream probe, and an RGB24 frame is copied instead of converted | `src/media/decode/decode.cpp` of the v0.4.2 tree |

## P3: runtime model defaults

### What the port does

The server holds the serving defaults in one atomic snapshot. A handler loads one snapshot per
request and passes it to the generation service, which reads its mutable fields from the
snapshot instead of its own copy. The endpoint replaces the snapshot:

- The route is registered only when `NINFER_LAUNCHER_TOKEN` is set in the environment. A request
  without that token in `X-NInfer-Launcher` is answered 403 with no body.
- The body is a JSON array of serving options. A body that is not an array, an option outside the
  mutable set, an option without its value, an option carrying a NUL byte, or more than 24
  options are answered 400 with `{"error": "..."}`.
- The accepted options are `--default-max-tokens`, `--default-thinking-budget`, `--no-thinking`,
  `--preserve-thinking`, `--no-prefix-reuse`, `--greedy`, `--temperature`, `--top-p`, `--top-k`,
  `--min-p`, `--presence-penalty`, `--frequency-penalty` and `--seed`.
- The options are parsed by the serving parser, so they carry the parser's own validation and
  ranges. The artifact in the synthetic argv is a placeholder the parser does not open.

The seven mutable fields are the token cap, the thinking budget, whether thinking is on, whether
closed reasoning is kept, the prefix cache, the greedy flag and the sampling overrides. Every
other field of the snapshot keeps the value the server started with.

### Deviations from the upstream v0.4.2 source

- **`--default-thinking-budget` instead of `--thinking-budget`.** This fork's option carries that
  name; the upstream one is a different option. The upstream spelling is refused here.
- **No `max_output_tokens` ceiling.** The upstream endpoint refuses a cap above the server's
  `max_output_tokens`; this fork has no such field, and `--default-max-tokens` is the cap the
  request limits carry.
- **The launcher token is an additional credential.** The upstream endpoint is the only gate on
  that route; here the API key still applies to every API route, so a server with `--api-key`
  needs both credentials on this route.
- **`/props` reports the live defaults.** The upstream v0.4.2 tree has no `/props` route, so
  there was no precedent to follow. This fork's `/props` reports the snapshot for the mutable
  defaults (the token cap, the sampling parameters, the greedy flag and the thinking mode) and
  the model's own settings for the rest (its path and its modalities), so a router that serves
  several models still names the model the request leased.

### The list names the whole mutable set

An option the list does not name falls back to the serving parser's default, not to the value the
server started with, because the endpoint parses the posted list on its own and copies the parsed
values over the snapshot. A launcher that posts `[]` therefore resets every mutable field to the
parser's default: the token cap becomes unset, and `/props` reports `n_predict: -1`. To keep a
startup value, post it. This matches the upstream source, which reads the same way.

### Verification

The endpoint was verified against a running server with the production artifact and the
production command (the API key dropped, so the launcher token was the only gate).

| Check | Result |
|---|---|
| The route is absent without `NINFER_LAUNCHER_TOKEN` | 404 |
| No header, and a wrong header | 403, no body |
| A body that is not JSON, not an array, an unknown option, an option without its value, more than 24 options | 400 with the reason |
| The accepted option list | 200 with `{}` |
| The snapshot before any request | `n_predict: 16384`, the startup value |
| `POST ["--default-max-tokens","8"]` | `/props` reports `n_predict: 8`, and a chat request without `max_tokens` answers 8 tokens |
| `POST ["--default-max-tokens","16384"]` | `/props` reports `n_predict: 16384`, and the chat request answers its natural length |
| `POST ["--temperature","0.5"]` | `/props` reports `temperature: 0.5` |
| `POST ["--greedy"]` | `/props` reports `temperature: 0.0` |
| `POST ["--no-thinking"]` | the answer carries no reasoning |
| `POST []` | `/props` reports `n_predict: -1` |
| `/props` keeps the model's own path and modalities | `model_path` is the served artifact, `modalities.vision` is true |

The request-side surface is covered by `tests/test_model_defaults.cpp` (`ninfer_model_defaults_test`),
which drives the same free function the route calls.

### The wiring reaches further than the endpoint

The snapshot reaches the generation service through six methods (`prepare`, `stage`, `stage_read`,
`submit_branches`, `count_prompt_tokens` and `render_prompt`), and the service passes it on to
the staged request. Each of them takes the snapshot as a trailing optional argument, so a caller
that has none keeps the startup options. The handlers load one snapshot per request and pass it
down; a request in flight keeps the snapshot it started with.

The snapshot is a full copy of the server's options, so the fields the endpoint does not own
keep their startup values. The per-model copies the generation service makes at load time keep
their own values: a family that forces a setting at load (Gemma 4 answers without thinking unless
`enable_thinking` asks for it) is not changed by a later `POST`, because the snapshot carries the
server's `enable_thinking` and the service reads the snapshot's. A launcher that posts thinking
settings therefore decides them for every model.

## P4: the media decode fast paths

### What the port does

- A still image that is a single PNG stream skips `avformat_find_stream_info`: the codec and the
  frame geometry are in the container, and the probe only costs time.
- An RGB24 frame with no alpha and no rotation is copied row by row instead of being handed to
  the scaler, which would convert RGB24 into RGB24.
- Both the decoding path and the inspecting path ask for a still image, so a PNG that is only
  inspected is decoded the same way.

### Deviations from the upstream v0.4.2 source

The upstream condition names a demuxer format (`png_pipe`) that does not exist in either image's
libavformat: the upstream fast path is dead code there. This fork uses a condition that is true
on the live library instead: a still image, one stream, the PNG codec, and a known frame size.

### Verification

The decoded bytes are the oracle. The old and the new `decode.cpp` were compiled on the host
against the host's FFmpeg (60.16.100) and run over the repository's media fixtures and PNGs
generated for the measurement: the RGB output, its length and its hash are identical for every
file, including the video containers, which take the unchanged path.

| Image | Before | After | Change |
|---|---|---|---|
| 512x512 PNG | 5.6 ms | 5.5 ms | -2 % |
| 1024x768 PNG | 15.9 ms | 14.4 ms | -9 % |
| 2048x2048 PNG | 66.3 ms | 57.7 ms | -13 % |
| 4096x4096 PNG | 247.9 ms | 210.4 ms | -15 % (-37 ms) |

The end-to-end effect on the production workload is below the measurement noise: the same image
chat request against the baseline image and the ported image answers with the same bytes (the
same content hash on all three images) and the same prompt time (315.9 ms against 318.2 ms for
the 512x512 image, 760.7 ms against 760.9 ms for the 1024x768 one). The prompt time is spent in
the vision tower, not in the decode, so the fast path shows in the decode step and not in the
request.

## The upstream trunk (2026-12-22)

The upstream `master` carried 54 new commits since the fork's base (`b8b242ede..8f6483d91`).
They fall into four groups.

**Tuning constants and device profiles.** `6711743a2` drafts seven tokens with DFlash2 on Volta,
`8f5343ce3` adds the fused Q8_0 vector route of the V100 and the P40, `7b2841c97` chooses the
NVFP4, PTQ1_0, Muse and Mistral 5 routes by measurement rather than by card, and `e4a9b71ea`
moves the dense products of the Turing cards to their FP16 projections. These are measurements
of other cards: the V100 rows that changed are the 32 GB one and the P40, and this fork's own
V100-SXM2-16GB row is byte-identical to the upstream one. The route tables of the sm_86, sm_89
and sm_120 cards differ widely between the two trees, which is what the upstream rule that an
inherited route table is a hypothesis until it is measured on the card says. **This fork's
`device_profiles.json` is not to be replaced by the upstream one.** The DFlash2 drafting needs a
drafter this fork's Qwen4 artifact does not carry (it has an MTP block), so `6711743a2` does not
apply to the production artifact either.

**Muse and GGUF.** `ce28e6658` (the GSQ-RCO IQ3_XXS build), `c85fda58e` (each vision object
staged once), `37ced8a73` (packed INT4 codes ordered for the tensor cores), `0476bbf76` (wide
Muse projections reuse their activation tiles), `1dd197e0a` (the Flint expert workspace and the
Muse projection padding), `fec7f3bf0` (paired INT8 verification rows), `7adf21d11` (three GGUF
draft tokens) and `6bfbf5731` (the V100 and P40 rows of the IQ3_XXS build). The Muse family is
supported here, not worked on; these are inert for the Qwen4 route.

**Fixes that reach this route.** `2fb6e2cff` orders a warp's shared sums between two experts of
a decode call (three lines in `src/ops/linear/gguf/ggml_bridge_vec.cuh`), `dbccce53f` gives the
sampling warm-up defined logits and token counts (five lines in
`src/runtime/engine/sequence_core.cpp`), `0ae307fea` returns a namespaced tool name as the
declared tool (the shared tool-call parser), `2e2f7aff7` encodes parallel video items without an
environment switch (the Qwen4 executor), `9cf3c8a4b` drops a span's prefetched layers after a
failed read, and `35b990a7f` refuses a direction adapter the DeepSeek release does not have.
`9db1aec5d` shares one pinned-memory allowance among the GPUs of a group, on Windows only.

**Repository and release work.** `57a7b0508` moves the adapter source and site key checks into
one place, `bc56b649c` reports the active LoRA adapters in the generation headers, `824b9d8e3`
loads the OpenUncensored direction adapters on four more models, `ffef4f13c` moves stray
comments back to the functions they describe, `b2293b9ea` stops a release that breaks the source
rules, `5c3d04ad6` runs five tests on the cards and options they were written for, and
`300e29a0f` makes the Windows test bundle build cleanly.

### What to port next

The fixes that reach the production route, in the order of what they cost:

1. `2fb6e2cff` (the shared expert sums). Three lines in the GGUF vector bridge, and the Qwen4
   route is a MoE decode that shares a warp between two experts. Verify with the decode
   throughput and the expert-sum oracle.
2. `dbccce53f` (the warm-up logits). Five lines, and the warm-up runs on every start.
3. `0ae307fea` (the namespaced tool name). The shared tool-call parser; the fix is in the
   frontend every family shares.
4. `2e2f7aff7` (the parallel video items). A refactor of the Qwen4 executor that removes a
   switch; the vision tower is enabled on the production route.

`37895edee` (the single-warp fused Q8_0 SwiGLU below sm_90) waits for a Q8_0 GGUF model on this
host. The Muse and GGUF group waits for Muse to become more than supported.
