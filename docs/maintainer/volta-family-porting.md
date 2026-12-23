# Porting the upstream Muse, DeepSeek-V4.1 and Mistral 5 family updates

Twenty-four upstream commits of the Muse, DeepSeek-V4.1 and Mistral 5 families were ported into
this fork on 2026-12-23 and released as `v0.1.4` (build stamp `2026-12-23-19`). The upstream
source is `iamwavecut/ninfer-all`; the fork's own tree is `mizuno1982/ninfer-volta`.

The port followed the rule this fork uses for every batch: check what the local tree already
supports, port only what is missing, measure the effect, and revert what has none.

## What was ported

| Upstream | Fork | Upstream subject |
|---|---|---|
| `0476bbf76` | `5e6163533` | reuse activation tiles in wide Muse projections |
| `1dd197e0a` | `cd40477a3` | reuse Flint expert workspace, trim Muse projection padding |
| `824b9d8e3` | `57fec5152` | load OpenUncensored direction adapters on four more models |
| `35b990a7f` | `fd7019299` | refuse a 1214 direction adapter on the 1017 release |
| `57a7b0508` | `e944023b4` | check every family's adapter sources and site keys in one place |
| `37895edee` | `fc39f3792` | calibrate the single-warp fused Q8_0 SwiGLU below sm_90 |
| `7b2841c97` | `bbb54fe91` | choose the NVFP4, PTQ1_0, Muse and Mistral 5 routes by measurement |
| `37ced8a73` | `ed3b8e147` | order packed INT4 codes for the tensor cores, share activation reads |
| `ce28e6658` | `2d44142b6` | run GGUF text blocks, convert the GSQ-RCO IQ3_XXS build |
| `c85fda58e` | `e4f12c88e` | stage each vision object once, record the IQ3_XXS measurements |
| `fec7f3bf0` | `07136a46f` | pair INT8 verification rows on every card |
| `6711743a2` | `f2c90e990` | draft seven tokens with DFlash2 on Volta |
| `7adf21d11` | `1fb79bee8` | draft three tokens over GGUF text before Ada |
| `640be161e` | `635e61746` | Mistral 5 peers borrow a prompt chunk's pair buffers |
| `2caaf290a` | `619cf5c77` | DeepSeek peers borrow a prompt chunk's expert workspace |
| `72fc10282` | `20c58ca54` | Mistral 5 CPU share of a narrow call's misses under tensor parallelism |
| `b25a012ec` | `5ba5b02b8` | DeepSeek CPU share of a call's misses on every rank |
| `610114bed` | `208df67bb` | run the loop adapters of DeepSeek-V4.1-Flash-1214 |
| `717fc1da9` | `5581b802a` | let decode steps leave the loop once their tokens have halted |
| `21536a874` | `963879430` | lend in DeepSeek's shared prompt pass, give the loan back on failure |
| `17fe41bb8` | `41214115e` | several devices' CPU pools keep to one pool's threads |
| `36bd08d54` | `9c85c7a53` | accept a base artifact's routing profile beside a loop adapter |
| `602e92ef4` | `278ef2b40` | run a loop adapter's passes inside the reasoning only |
| `e97019e2f` | `a35233aae` | adapt the draft width over GGUF text blocks |

Two upstream commits had conflicts that were resolved by hand, both in favour of the upstream
master form: the Mistral 5 executor keeps the upstream CPU-share block and the fork's elastic
peer handling together, and the DFlash2 gate uses a new `head_compute_capability()` helper that
returns `10 * major + minor` (70 on Volta) where the fork's `head_compute_major()` returned only
the major version.

## What the port reaches on this fork's hardware

The drafting paths of this batch are not reachable on the two-card reference host. The automatic
draft branch in `src/runtime/engine/engine.cpp` requires `max_concurrency == 1` and a single
device, so the seven-token DFlash2 path, the three-token GGUF draft and the adaptive draft width
stay off under `--tensor-parallel` with `--max-concurrency 8`. They are compiled and linked; the
host cannot exercise them.

Two of the ported changes are compiled out on `sm_70` and change nothing here:

- the packed INT4 ordering for Muse (`ed3b8e147`) sits behind `__CUDA_ARCH__ >= 800` in
  `src/ops/linear/q4/fractional.cu`, and the Muse artifact on this host is NVFP4, not
  `FRACTIONAL_Q4_G256`;
- the staged PTQ1_0 route (`bbb54fe91`) sits behind `__CUDA_ARCH__ >= 800` in
  `ggml_bridge_ptq1.cuh`, where the Volta tier answers `false` for both the old and the new
  predicate, so the V100 route is unchanged.

The `__CUDA_ARCH__ == 700` block of `src/models/mistral5/attention.cu` is the Volta path itself
and was exercised.

## Verification

Both sweeps ran on the reference host (2× Tesla V100-SXM2-16GB, NVLink, tensor parallelism 2)
against the production settings, with the production service stopped and restored afterwards.
Correctness is a byte comparison of twelve output files, taken in all four arms of each ABBA
sweep.

**Qwen4-35B-A3B-UD-IQ4_XS, 8K-prompt decode** (tokens per second, seeds 9101–9105):

| Seed | family A | baseline 1 | baseline 2 | family B |
|---|---|---|---|---|
| 9101 | 130.6 | 130.1 | 134.2 | 140.6 |
| 9102 | 135.1 | 138.4 | 135.0 | 138.7 |
| 9103 | 133.8 | 133.2 | 131.4 | 136.8 |
| 9104 | 136.2 | 130.4 | 135.1 | 136.1 |
| 9105 | 43.5 (wall-clock outlier) | 133.9 | 148.2 | 132.5 |

Median 135.6 against 134.05 for `v0.1.3` (+1.2 %); the four clean seeds are all positive but
n = 4 gives p = 0.125, so the difference is inside the run-to-run noise and no regression is
claimed. MTP acceptance 74.88 % against 74.11 %. All twelve output files are byte-identical in
all four arms.

**Muse Glimmer 1.5 30B (NVFP4), 8K-prompt decode**: 36.3–36.6 tokens per second in every arm of
both sweeps, unchanged; prefill 2.05–2.06k tokens per second; weights 16.9 GiB in 8.4 s; engine
ready in 14.7 s. All twelve output files are byte-identical in all four arms.

**128K context**: the family mean of 120.4 against 124.55 for the baseline is not a difference:
a later four-arm comparison repeated the baseline at its end and the baseline moved from 117.6
to 123.8 on its own (5.3 %).

## The upstream expert-tile commit this fork does not take

Upstream `62955937e` removes the 16-column tile from `src/ops/linear/gguf/ggml_bridge_sm70.cuh`
with the note that "16 columns lose to 32 at every average (measured with six types on a Tesla
V100)". On this fork's production workload the opposite holds: with the 16-column tile removed,
the Qwen4-35B-A3B 8K decode median fell 2.1 % and the MTP acceptance fell from 75.3 % to 73.3 %.
The fork therefore keeps the 16-column tile, which `cd6411f96` restores over the ported commit.

`src/ops/linear/gguf/ggml_bridge_sm70.cuh` is a frozen file for upstream syncs: upstream master
carries the removal, and a sync that takes it brings the regression back.

## The route catalog and the device profile

`bbb54fe91` chooses routes by measurement, which changes the route catalog digest. A stored
device profile whose `calibration.route_catalog` no longer matches is ignored with a warning, and
nothing re-calibrates it automatically (`src/runtime/engine/device_profile.cpp`). The engine then
runs on the built-in keys of the device (46 on the V100) instead of the measured ones (59 for
`v0.1.3`, 60 after the re-measurement of this release).

The measured cost of that fallback is not separable from the run-to-run drift: a four-arm
comparison of the baseline profile, the re-measured profile and the built-in keys gave 137.3,
136.4 and 134.0 tokens per second on the same seeds, while the baseline's own repeat drifted
1.5 % on the 8K workload and 5.3 % on the 128K workload.

Re-measuring costs about 35 s on this host:

```bash
docker run --rm --gpus all \
  ghcr.io/mizuno1982/ninfer-volta:v0.1.4 \
  calibrate --device-profile calibrate
```

## Verification gaps

- The published image carries no test binaries, so the upstream unit tests (`ninfer_linear_gguf_mmq_store_test`,
  `ninfer_linear_gguf_moe_glu_activation_test`) did not run. The byte-identical end-to-end output
  is the substitute evidence, and it is weaker than an independent oracle for the CUDA math.
- DeepSeek-V4.1 and Mistral 5 have no artifact on this host, so their ports are compile-verified
  only. Their changes sit in `.cpp` files and outside every `__CUDA_ARCH__` guard, so they do
  run on `sm_70`; their behaviour is untested.
- The concurrent Muse case was served with eight HTTP 200 responses, but the per-request
  throughput of that case was not recorded.
- The statistics above rest on four clean seeds per comparison; the claim is that the difference
  does not exceed the noise, not that the difference is zero.

## Upstream commits left out

`8f5343ce3` (a fused Q8_0 route for the Tesla V100 and the P40), `e3f3e8b82` (non-UTF-8 bytes in
JSON responses) and `a1defc066` (one expert sum for wide GGUF calls) are candidates for a later
batch. `2e2f7aff7` (a vision refactor), `e4a9b71ea` (Turing FP16 projections), `fc7f56d90`
(Windows host memory) and `62955937e` (the expert tile above) are not taken.
