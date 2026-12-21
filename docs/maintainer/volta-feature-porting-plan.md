# Porting the Volta feature set: W16, DFlash2 and the NVLink decode path

Status: scoping complete, implementation not started. This is the plan for the second half of
the Volta fork, after the rebase onto upstream master (`47d3a96b6`) that restored the ordinary
model on 16 GB V100 cards.

The reference implementation is `tuxKOH/ninfer-v100xN` at `6d0a2539`, which is exactly the
tree in `/data/dsh/home/build/ninfer/v041-src` (its `upstream` remote is that repository and
the local HEAD is its master).

## What each feature is

**W16** is the 16-wide hyper-connection profile of Qwen4-35B-A3B. The ordinary profile mixes
four hyper-connection streams with `ops::hyper_connection_read/write`; W16 replaces that mix
with a packet formulation over 64 partials x 4 streams, published rank-locally and pulled by
the peer, with a `0x7f7f` payload sentinel and two-epoch packet recycling. Its weights are
not the standard hyper-connection tensors: they arrive as an
`experimental/hcx-w16/...` companion (per-layer `attention`/`moe` `up`/`down`/`injection`/
`norm`, per-layer `projection/codes` and `projection/scales`, plus `final` and `draft`
stacks).

**DFlash2** is the drafter the Qwen4 target uses instead of MTP. It is a companion shard of
its own (`weights[rank].dflash`, `src/targets/qwen4_35b_a3b/impl/program.cpp:125-126`), with
its own projection stack and a per-step selection over the drafted positions
(`append_dflash`). Upstream's master carries a DFlash2 route for Muse Glimmer
(`src/models/muse_glimmer`), not for Qwen4.

**The NVLink decode path** is the cross-rank cooperative decode: the routed experts, the
hyper-connection mix and the argmax all take part in a per-step exchange between the two
cards. v100xN implements it with `hc_packets` / `argmax_packets` buffers sized by
`ops::kGatedResidualTp4PacketPacks`, epoch counters, and a graph-capture peer bridge
(`DecodeGraphPeerBridge`, `DecodeGraphPeerCapture`). This fork's upstream base has the
device-side plumbing (`src/core/nvlink.cpp`, `src/core/peer_preflight.cpp`) but no peer
bridge in the decode graph.

## Why this is a port, not a copy

v100xN's Qwen4 implementation is a separate target (`src/targets/qwen4_35b_a3b/`, 7629 lines)
with its own model view, loader, program and text decoder. This fork's Qwen4 is
`src/models/qwen4_exp/` with a different loader, executor and Engine core
(`src/runtime/engine/qwen4_exp_core.cpp`), and upstream rewrote large parts of both since the
v100xN base. The kernels port cleanly; the integration does not.

## Work packages, in dependency order

**1. Artifact path (no GPU).** The W16 artifact is a v2 container; this fork's reader
accepts only v3 and v4 (`src/artifact/reader.cpp:86-92`, which tells the user to run the
upgrade tool). `tools/upgrade_ninfer_v2_to_v3.py` whitelists only the `qwen3.5`/`qwen3.6`/
`qwen3.8` identities (`KNOWN_COUNTS`) and emits a `qwen3_5_text` schema; the W16 identity is
`qwen4-35b-a3b` with the `Qwen4ExpForCausalLM` (`qwen4_exp_text`) schema, its experts packed
per layer rather than per expert, and formats the tool does not know (`W8G128_F16S` with
`volta-w8-n32k16-v1` / `volta-w8-n8-k16-v1` layouts, `volta-w8-n32k16-v1` on the lm head).
The upgrade needs a W16 branch: the Qwen4 text config from
`src/models/qwen4_exp/config.cpp`, per-layer expert bank bindings, the W16 and DFlash2
companion bindings, and the MTP component. The transformation is data-only and verifiable
without a GPU.

The conversion is a re-binding, not a re-frame (measured 2026-12-21, see below): the production
v3 artifact stores its weights as packed `weight/NNNNNN` blobs addressed by a `bindings` map
of parameter to object and byte range, while the W16 v2 container stores 2122 separate blobs
named by parameter group. The upgrade tool therefore has to decide the packing, not just move
bytes.

**2. Options and gating.** `--qwen4-hcx-w16`, `--volta-fast-decode`,
`--qwen4-short-dense-attention` in `include/ninfer/engine_options.h` and
`apps/cli/options.cpp`, with v100xN's checks (`src/targets/qwen4_35b_a3b/package.cpp:110-130`):
TP degree 2 or 4, `--volta-fast-decode`, native MTP4, text only, no vision, prompt at most
2051 tokens, direct peer access.

**3. Weight binding.** The loader must bind the W16 companion tensors and the per-layer
expert bank, and the QPN prepack (`src/ops/linear/nvfp4/nvfp4_prepack_sm70.cu`, already in
the tree but with **no caller**) must be invoked at load time: the load-time permutation that
produces the QPN weight image is what makes the sm_70 NVFP4 route reachable from an
artifact.

**4. Executor.** The W16 mix is a different algorithm from `ops::hyper_connection_read/write`:
a packet formulation with rank-local publish, peer pull, `0x7f7f` payload sentinel and
two-epoch recycling. The fork's `tensor_parallel` abstraction has a different mailbox
lifecycle, so the protocol is adapted rather than copied.

**5. Graph capture.** The exchange crosses ranks inside one decode graph. The fork has a
graph-capturable multi-rank exchange already: `src/core/fast_decode_exchange.h`
(`FastDecodeExchange`) captures an entire multi-layer pass into one CUDA graph with a single
fork and join event, using device-side 64-bit epochs over mapped pinned host flags. It is a
mapped-host exchange rather than a device-to-device peer bridge, it is used today by the
DeepSeek V4.1 family (`src/models/deepseek_v41/executor.cpp:1892-1909`), and the Qwen4 path
does not use it. The W16 packet exchange can either build on it or add a device-side peer
bridge of its own; either way the fork has a capture skeleton to build on, not a blank page.

**6. DFlash2 for Qwen4.** Corrected 2026-12-21: the fork already has the Qwen4 DFlash2 route.
Upstream landed it on 2026-12-04 (`3255f5b71`, "feat(qwen4): DFlash2 drafting for
Qwen4-35B-A3B and faster decode steps", an ancestor of the fork base), the engine serves it
(`--spec dflash2`, 1..7 drafts a round, `src/runtime/engine/qwen4_exp_core.cpp:312-313`), and
published artifacts carry the drafter (RadixArk's and OceanZ's DFlash2 components,
`docs/qwen4-35b-a3b.md`). What remains for this package is the artifact, not the code: the
production IQ4_XS artifact carries the MTP block but no DFlash2 component, so serving DFlash2
means pointing production at an artifact that carries one. The reference's own two-card
measurement argues against it anyway: its TP2 DFlash2 with 7 drafts decodes 113.63 tok/s at 2K
and 87.74 at 85K against MTP3's 132.78 and 99.19
(`v041-src/docs/performance.md`, "TP2 and TP4 xhigh coding decode"). DFlash2 wins on four cards
(235-253 tok/s), not on two.

**7. The peer path.** Once (4) and (6) exist, the NVLink cooperative decode is the same
exchange that (4) already needs: the argmax packets and the hyper-connection packets, the
epoch counters and the graph bridge. `src/core/nvlink.cpp` and
`src/core/peer_preflight.cpp` provide the device-side precondition checks.

**8. Speculation under concurrency (the wide exact-column path).** This package is not a port
from v100xN; it is the fork-side prerequisite the MTP4 investigation exposed. Measured
2026-12-21 with `--max-concurrency 8`: the engine drafts **nothing** in the steady state of an
eight-request decode. The verification column budget on this route is eight
(`exact_columns()`, `src/models/qwen4_exp/executor.cpp:13077-13080`), and
`device_mtp_drafts()` (`src/models/qwen4_exp/verification.h:14-24`) divides that budget by the
number of active rows, returning zero once the rows outgrow it. The wide path would give 64
columns (`ops::gguf::kWideVectorColumns`, `src/ops/linear/gguf/ggml_bridge_args.h:38`) and let
several rows hold drafts at the same time, but `wide_columns_exact()`
(`src/models/qwen4_exp/executor.cpp:2296-2313`) is false on this route and the failing
sub-condition has not been isolated (open question 16 in `volta-integration-research.md`). The
package is to find that condition, satisfy it without changing the arithmetic, and then measure
the aggregate. The win this buys is the one v100xN's own numbers show for concurrent MTP on a
route where a draft is cheap; here a draft is a full MoE step, so the payoff must be measured
rather than assumed.

## Verification for each package

| Package | Evidence |
|---|---|
| 1 | The upgraded artifact's directory parses with `src/artifact/reader.cpp`; its binding names match the production v3 artifact's vocabulary for the shared weights |
| 2 | `ninfer --help` lists the flags; a rejected combination fails with the ported message |
| 3 | The QPN prepack produces a weight image the sm_70 route consumes; the loaded weights match the artifact's bytes |
| 4 | The W16 mix against a naive oracle at the ported shapes, and a decode step against the ordinary profile on the same prompt |
| 5 | A captured decode graph that reproduces the eager result exactly |
| 6 | The drafter's proposals against the artifact's own reference output |
| 7 | A two-rank decode that matches a single-rank reference within the stated tolerance |
| 8 | An eight-request decode drafts on every round (drafts per request rise above the measured 3-5) and the aggregate beats the no-speculation control by a margin above the run-to-run spread; the drafts the engine takes never exceed the column budget the verification kernel actually has |

## Measured context (2026-12-20)

- `ninfer-v100:0.4.1` (v100xN) served `w16.ninfer` with `--tp 2 --qwen4-hcx-w16
  --qwen4-short-dense-attention --volta-fast-decode --spec mtp --draft-tokens 4
  --lm-head-draft`. Its last logs show a 67,854-token request prefilling at 1,023 tok/s for
  50 s and then the client disconnecting with `gen=0`; the W16 gate admits prompts of at most
  2051 tokens.
- This fork's W16 kernels compile (`gated_residual_w16_tp2.cu`, 660 lines) but nothing
  references them, and no kernel of theirs has ever been executed.
- After the rebase, the ordinary model serves at parity with the production image
  (AGG8 269-286 tok/s against the baseline's 272-288 tok/s; 128K cold prefill 4.01k-4.06k
  tok/s against 4.01k-4.05k), which is the condition the W16 work has to preserve.

## Measured context (2026-12-21)

The host artifact `/data/build/ninfer-convert/output/w16.ninfer` (46,101,200,896 bytes) was
read with the v2 framing of `tools/upgrade_ninfer_v2_to_v3.py` to establish what package 1 has
to transform.

- **Identity.** `{"model_id": "qwen4-35b-a3b", "weights_id":
  "nvfp4-w8g128-n8k16-w13k32-mtp-w2k4-hcx-w16-draft"}`. The reference tree produces exactly
  this identity in `tools/convert/qwen4_35b_a3b/hcx_w16.py:27`.
- **Contents.** 2122 objects: 2117 tensors and 5 resources (`model/config.json`,
  `model/quantization.json`, `frontend/tiktoken.model`, `frontend/tokenizer_config.json`,
  `frontend/generation_config.json`). The tensor names group as `native/model` (1355),
  `experimental/hcx-w16` (410), `text/layers` (320), `native/mtp` (31) and `native/lm_head`
  (1).
- **Formats and layouts.** BF16 (1106), FP16 (369), FP8_E4M3FN (208), W8G128_F16S (148), FP32
  (161), U8 (122), I64 (3); layouts `contiguous-le-v1` (1969), `volta-w8-n8-k16-v1` (140),
  `volta-w8-row-k8-v1` (7) and `volta-w8-n32k16-v1` (1). The three Volta layouts and the
  `W8G128_F16S` format are the reference tree's own: `tools/artifact/layout_metadata.py:117-119`,
  `src/artifact/storage_layouts.cpp:186-190`, `src/artifact/reader.cpp:128-130`.
- **Object schema.** Tensors carry `name`, `kind`, `format`, `layout`, `shape`, `offset` and
  `bytes`; resources carry `name`, `kind`, `encoding`, `offset` and `bytes`. That is the schema
  the reference tree's reader parses (`src/artifact/reader.cpp`, `parse_object`, `parse_tensor`,
  `parse_resource`), and the schema this fork's reader has no path for.
- **Config.** `model/config.json` is the `Qwen4MoeForConditionalGeneration` config (hidden
  2048, head_dim 256, `full_attention_interval` 4, `hc_count` 4, `hc_lowrank` 256), which
  matches the production v3 artifact's `Qwen4ExpForCausalLM` text config in the shared
  geometry (40 layers, 16 query heads over 2 KV heads, 32 GDN value heads, 256 experts of
  width 512, 8 a token, `ngram_size` 3, `heads_per_ngram` 8, `ple_layers` [1]). The port can
  therefore reuse the production text config instead of inventing one.
- **Binding model.** The production v3 artifact keeps 1182 packed `weight/NNNNNN` blobs and a
  `bindings` map from parameter to object plus byte range; the W16 v2 container keeps one blob
  per parameter group. Package 1 decides the packing and the ranges.
- **How the reference runtime binds W16.** By object name, in its own target
  (`src/targets/qwen4_35b_a3b/impl/model.cpp:110`, `:291-294`): `experimental/hcx-w16/layers/N/`,
  `experimental/hcx-w16/final/` and `experimental/hcx-w16/draft/final/`. This fork's
  `qwen4_exp` loader has no equivalent vocabulary, so the W16 companion needs new bindings as
  well as new bytes.
- **Not yet run.** The artifact has never been served by this fork: the loader rejects it at
  startup with "NInfer v2 artifact is not supported" (verified on the host on 2026-12-21), and
  no W16 kernel has run on a GPU on any host.

## Measured context (2026-12-21, MTP draft window)

The reference's headline MTP4 result was tested on the production artifact rather than taken on
trust; the full record is `reports/2026-12-21-mtp-draft-window-ab.md`.

- MTP4 is the **slowest** window measured on this route: single-stream 106.2 tok/s against
  window 1's 133.4 and the no-speculation control's 105.6. Window 1 is the best of the four
  (+26.3 % over the control in single-stream, +34.6 % at 80K context).
- The reason is the price of a draft step, not the acceptance rate. Acceptance decays exactly as
  the reference reports (position 1 about 62 %, position 2 about 24 %, position 3 about 6 %,
  position 4 about 1 %), but on this route only the first position repays its cost: the base step
  is 9.28 ms and each further position adds 1.2-2.9 ms for at most 0.25 tokens a round.
- The reference's numbers come from a QUASAR NVFP4 artifact with an `int8` G64 KV cache on a
  four-card NVLink host; this route is an IQ4_XS artifact on two 16 GB cards over a two-stage
  pipeline. A window tuned on one artifact is not transferable to the other.
- The eight-request aggregate is 280-283 tok/s for **every** window and for no speculation at
  all, because the engine stops drafting above four concurrent rows (package 8).
- The reference's own W16 serving line used `--draft-tokens 4` on the artifact that package 1
  has to convert. Package 8's outcome decides whether that value survives the conversion.
