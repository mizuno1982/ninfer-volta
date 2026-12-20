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

**5. Graph capture.** The exchange crosses ranks inside one decode graph. The fork's decode
graph has no peer bridge, so without it the op must run eagerly, at a measured decode cost.

**6. DFlash2 for Qwen4.** The drafter's companion shard, its projection stack and its
selection over drafted positions. Upstream's DFlash2 belongs to the Muse Glimmer family and
its family code does not carry over.

**7. The peer path.** Once (4) and (6) exist, the NVLink cooperative decode is the same
exchange that (4) already needs: the argmax packets and the hyper-connection packets, the
epoch counters and the graph bridge. `src/core/nvlink.cpp` and
`src/core/peer_preflight.cpp` provide the device-side precondition checks.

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
