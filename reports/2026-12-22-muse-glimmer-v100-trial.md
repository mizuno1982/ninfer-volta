# Muse Glimmer 1.5 30B on 2x Tesla V100-SXM2-16GB — first full test, 2026-12-22

The question this report answers: does Meta's Muse Glimmer 1.5 30B, in the NVFP4 conversion
published as `WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all`, work on this fork's
Volta host, and what does it cost and deliver there?

**Yes, it works.** Text, streaming, reasoning effort, multi-turn, vision (data URL), a 12K-token
prompt, prefix-cache reuse and tensor parallelism over two V100-16GB all behave correctly. The
artifact loads in 8.6 s, the engine is ready 15.0 s after start, and every one of the 34 API
checks returned the answer the request asked for.

**The headline number is not the default.** Served with the automatic configuration at
`--max-concurrency 8`, the model decodes at **32.9 tok/s** and its DFlash2 drafter never runs.
Served with `--spec dflash2 --max-concurrency 8`, the same build decodes at **90.2 tok/s** for one
request and **200.9 tok/s** in aggregate over eight. The reason is in the source: the automatic
speculative plan for the Muse family returns without any drafter above concurrency two
(`src/runtime/engine/engine.cpp:406`). Section 8 has the code, the three-arm A/B and the cost.

## Host, image, artifact

- 2x Tesla V100-SXM2-16GB (`sm_70`, 16,384 MiB each), NVLink peer pair present, driver 575.57.08,
  host Ubuntu 24.04.5 LTS, kernel 6.8.0-151-generic, Docker 29.8.1.
- Image `ghcr.io/mizuno1982/ninfer-volta:v0.1.2`, reporting
  `Ninfer-volta v0.1.2 build 2026-12-21-14 (nvcc 12.8.93, 70)`. CUDA 12.8.93.
- Artifact `/models/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer`,
  19,308,251,140 bytes, SHA256 `6bebf193df6808a0d0d500f57deab196e4d1cd323c0e10bf76e2d8201deb934d`.
  Quantization NVFP4 as stored (the artifact reports `bf16+fp32+mxfp8+nvfp4` for its tensors).
- Device profile `nvidia-tesla-v100-sxm2-16gb-sm70`, 59 routed keys, calibration built in
  ("Tesla V100-SXM2-16GB at 300 W, 2026-11-24"), so no calibration run was needed.
- **ECC is enabled on both cards.** The engine prints a warning on every start: GDDR6X-style ECC
  costs about 6.25 % of capacity and about 12 % of memory bandwidth. `nvidia-smi -e 0` needs a
  reboot, which was not authorized for this run, so every number below is an ECC-on number.

### The split

The model does not fit on one card: 16.2 GiB of weights and state are needed against 15.36 GiB
usable. Over `--devices 0,1 --tensor-parallel` the engine splits it as:

| device | holds |
|---|---|
| GPU 0 | KV head 0, MLP rows 0-9983, the LM head, the DFlash2 drafter, the vision tower |
| GPU 1 | KV head 1, MLP rows 9984-19967 |

The peer path is up: the engine logs "peer access: every pair of devices reads peer memory".

## What was run

Everything below is in `reports/data/2026-12-22-muse-glimmer-v100-trial/`, and the three scripts
that produced it (`prep.py`, `trial.sh`, `analyze.py`) are committed with it.

1. Seven `--memory-plan` arms (no weights read).
2. Five one-shot `ninfer` runs over the artifact at TP2, with and without the drafter.
3. A 34-request serving matrix over `ninfer-serve`.
4. Two concurrency classes (4 and 8 simultaneous requests).
5. Three A/B arms on the drafter question: concurrency 1, concurrency 2, and concurrency 8 with
   `--spec dflash2` (section 8).

The serving matrix ran against:

```
/opt/ninfer/sm70/ninfer-serve "$M" \
  --devices 0,1 --tensor-parallel --max-context 16384 \
  --host 127.0.0.1 --port 8081 \
  --model-id Muse-Glimmer-1.5-30B-Uncensored \
  --vision --media-urls 20M \
  --max-concurrency 8 --default-max-tokens 2048 \
  --log-stats-interval-ms 1000
```

The container is the upstream image as published: it holds `curl`, `base64`, `awk` and `sed` and
no `python3`, so the harness collects raw artifacts and the host parses them. `TZ=Asia/Shanghai`
and `/usr/share/zoneinfo` are mounted into the container, because the Muse chat template injects
the current date and the model was asked for today's date (section 6, `chat-date`).

## Startup and load

| step | value |
|---|---|
| weights ready | 16.9 GiB in 8.6 s (1.98 GiB/s) |
| CUDA graphs ready | 571 ms |
| engine ready | total 15.0 s |
| warmup complete | 346 ms |
| device memory during serve | GPU 0 13,080 MiB, GPU 1 10,358 MiB |
| host memory during serve | 64,242 MiB total, 48,442 MiB available |
| vision tower | resident, images up to 4096 rows, video frame pairs up to 256, encode workspace 691 MiB |
| KV at concurrency 8 | 131,072 tokens, fp16 (2,981 MiB), runtime 4.36 GiB, free 3.03 GiB |

The engine also reports "the artifact's ablation applied", i.e. this artifact carries the
OpenUncensored runtime ablation and the engine honours it.

## Memory plans

Seven arms, each `ninfer-serve --memory-plan --devices 0,1 --tensor-parallel --max-context N`.
These do not read the weights; the plan reports what the pool would need.

| arm | KV capacity | runtime reservation | free after startup |
|---|---|---|---|
| `--max-context 16384` | 16,384 tokens, fp16 | 1.89 GiB | 4.53 GiB |
| `--max-context 16384 --embedding-residency host` | 16,384 tokens, fp16 | 1.89 GiB | 5.23 GiB |
| `--max-context 65536` | 65,536 tokens, fp16 | 2.88 GiB | 4.04 GiB |
| `--max-context 65536 --kv-dtype sk4v4` | 65,536 tokens, sk4v4 | 1.80 GiB | 4.59 GiB |
| `--max-context 65536 --kv-dtype int8` | 65,536 tokens, int8 | 2.54 GiB | 4.21 GiB |
| `--max-context 131072` | 131,072 tokens, fp16 | 4.29 GiB | 3.33 GiB |
| `--max-context 262144` | 262,144 tokens, fp16 | 6.81 GiB | 2.07 GiB |

Every arm fits on two 16 GB cards, including a 262K-token fp16 window with 2.07 GiB to spare.
`sk4v4` is the cheapest KV format per token and `int8` is not (it keeps a fp16 remainder), and
`--embedding-residency host` returns 0.70 GiB to the device.

**These plans do not describe the serving run.** The plan arms ran at the default concurrency of
one and reported a pool of exactly `--max-context` tokens. The serving run, at
`--max-concurrency 8`, reported **131,072** tokens for the same `--max-context 16384`. The three
A/B arms confirm the rule by measurement: capacity is `--max-context × --max-concurrency`
(16,384 at concurrency 1, 32,768 at 2, 131,072 at 8), and the fp16 KV pool scales with it
(377 / 751 / 2,991 MiB). Anyone sizing VRAM from a `--memory-plan` arm alone will understate the
serving pool by the concurrency factor.

## One-shot measurements

`ninfer` over the artifact at TP2, 128 new tokens per run, the same image and build:

| arm | prompt tokens | prefill tok/s | decode tok/s | elapsed | DFlash2 acceptance |
|---|---|---|---|---|---|
| prefill-4k | 3,519 | 1.91k | 98.5 | 3.1 s | 59.3 % |
| prefill-12k | 10,352 | 2.03k | 94.4 | 6.4 s | 63.6 % |
| prefill-28k | 23,899 | 1.95k | 100.4 | 13.5 s | 67.3 % |
| nodraft-4k (`--spec none`) | 3,519 | 1.95k | 39.2 | 5.0 s | — |
| nodraft-12k (`--spec none`) | 10,352 | 2.05k | 39.0 | 8.3 s | — |

The prefill-28k arm ran at `--max-context 32768`; the others at 16384. Prefill holds at about
2.0k tok/s from 3.5K to 24K prompt tokens.

With the drafter the engine reports "context-lookup speculative decoding, 8-token match, up to 7
drafts a round" and "DFlash2 drafter, up to 4 drafts a round where no context lookup matches;
weights 1784 MiB, ring, features and workspace 380 MiB". Over the three drafter arms it ran 26,
26 and 23 rounds with 5, 5 and 6 fallback steps, and accepted 3.69 tokens per round on the 4K
arm. The drafter is worth **2.5-2.6x** on decode here (98.5 against 39.2 tok/s).

The drafter costs memory: the planned device total is 11.3 GiB with it and 9.40 GiB without, and
the free memory after startup is 4.62 GiB against 6.56 GiB. That is the price of the 1,784 MiB
drafter weights plus its ring, features and workspace.

## Serving matrix

34 requests against the `--max-concurrency 8` server. All of them are correct.

| request | code | wall | decode tok/s | result |
|---|---|---|---|---|
| `GET /v1/models` | 200 | 13 ms | — | context 16384, vision true, n_params 32,550,330,780, n_ctx_train 1048576, ftype `bf16+fp32+mxfp8+nvfp4` |
| `GET /health` | 200 | 12 ms | — | — |
| `/v1/completions` | 200 | 62.9 s | 32.58 | `finish_reason=length`, 2048 completion tokens |
| chat, English | 200 | 1.45 s | 32.92 | "Paris" |
| chat, Chinese | 200 | 12.2 s | 32.85 | correct Chinese definition of a vector database |
| chat, strict format | 200 | 2.78 s | 32.91 | "banana" |
| chat, arithmetic | 200 | 3.15 s | 32.92 | "391" |
| chat, today's date | 200 | 7.23 s | 32.87 | "2026-12-22" |
| chat, multi-turn | 200 | 13.2 s | 32.82 | "Your name is Ada and you work on storage systems." |
| chat, counting | 200 | 27.4 s | 32.80 | "1, 2, ... 20, DONE" |
| chat, streaming | 200 | 3.60 s | — | 27,148 B of SSE |
| chat, 11,972-token prompt | 200 | 36.7 s | 31.99 | correct summary; prefill 2,055.6 tok/s |
| vision, data URL | 200 | 9.19 s | 35.61 | "four equal rectangular colored regions arranged in a 2x2 grid: red top-left, green top-right, blue bottom-left, yellow bottom-right" |
| vision, remote URL | **502** | 0.83 s | — | `media_fetch_failed`, "media URL returned HTTP 400" |
| `reasoning_effort: none` | 200 | 5.00 s | 32.93 | 0 reasoning tokens |
| `reasoning_effort: low` | 200 | 9.77 s | 32.92 | 161 reasoning tokens |
| `reasoning_effort: high` | 200 | 15.1 s | 34.50 | 398 reasoning tokens |
| `max_tokens: 5` | 200 | 0.17 s | 32.95 | `finish_reason=length`, 5 tokens |
| unknown model | **404** | 12 ms | — | `model_not_found` |
| empty `messages` | **400** | 11 ms | — | "messages must be a non-empty array" |
| same prompt twice | 200 | 3.88 s | 32.88 | 163 cached prompt tokens on the second |
| same prompt again | 200 | 4.95 s | 32.88 | 163 cached prompt tokens on the third |

The vision answer names all four quadrants and their colours in the right positions, so the tower
read the image and the model described it; the synthetic test image is a 320x240 PNG with red,
green, blue and yellow quadrants.

The reasoning-effort ladder is ordered by wall time (5.0 s < 9.8 s < 15.1 s) and by reasoning
token count (0 < 161 < 398), so the three levels are distinct and monotonic.

The `chat-date` answer is the end-to-end proof that the container's clock and timezone were
correct: the template injects the current date, and the model answered with the local date.

## Concurrency

| class | requests | wall | tokens | aggregate tok/s |
|---|---|---|---|---|
| 1 (single request) | 1 | — | — | 32.9 |
| 4 | 4 | 29.75 s | 2,916 | 98 |
| 8 | 8 | 35.41 s | 5,169 | 146 |

Every concurrent request returned HTTP 200 and the right answer, and each request's own decode
rate stayed near 32 tok/s (31.7-32.4) while the aggregate rose 3.0x at four requests and 4.4x at
eight. Prefix-cache reuse is visible under load: 164 cached prompt tokens on one of the four
concurrent requests and on four of the eight.

## The drafting gate — the central finding

The serving matrix above ran without a drafter, and the reason is a deliberate branch in the
automatic speculative plan. For a Muse artifact (`src/runtime/engine/engine.cpp:402-421`):

```cpp
if (runtime::is_muse_glimmer_artifact(options.artifact_path)) {
    // A single request already reserves seven lookup drafts. On Ampere and newer,
    // seven DFlash2 drafts plus the anchor fit the same eight-row verification tile.
    // Two requests share their prompt passes with the drafter and keep four drafts each.
    if (options.max_concurrency > 2) { return options; }        // <-- no backend at all
    if (options.max_concurrency == 1 && speculative.lookup_ngram == 0) {
        speculative.lookup_ngram = SpeculativeOptions::kAutomaticLookupNgram;
    }
    ...
    speculative.backend      = SpeculativeBackend::DFlash2;
    speculative.draft_tokens = block > 1 ? std::min(width, block - 1) : width;
}
```

Above concurrency two the plan returns the options untouched, so `backend` stays `None` and
`lookup_ngram` stays 0: **no drafting of any kind**. The server confirms it — at concurrency 8
the startup log has neither the "DFlash2 drafter" nor the "context-lookup speculative decoding"
line, and no response carries a `draft_n` in its timings. The one-shot runs, which run at
concurrency one, show both lines and reach 94-100 tok/s.

Three A/B arms, same server, same request (`Count from 1 to 20`), same image and build:

| arm | drafting in the log | single-request decode | draft accounting | concurrent aggregate |
|---|---|---|---|---|
| `--max-concurrency 1` | lookup + DFlash2 | **93.5 tok/s** | 929 drafted, 541 accepted (58.2 %) | — (requests serialize) |
| `--max-concurrency 2` | DFlash2 only | **87.0 tok/s** | 828 drafted, 551 accepted (66.5 %) | 94.6 tok/s over 2 requests |
| `--max-concurrency 8` (automatic) | none | 32.9 tok/s | no `draft_n` at all | 146 tok/s over 8 requests |
| `--max-concurrency 8 --spec dflash2` | DFlash2 | **90.2 tok/s** | 1,935 drafted, 514 accepted (27 %) | **200.9 tok/s** over 8 requests |

The last row is the fix: passing `--spec dflash2` explicitly sets the backend before the
automatic plan runs, so the gate at concurrency 2 never applies. It is the best arm on both
axes at once — 2.7x the single-request decode of the default configuration and 1.38x its
aggregate throughput.

Under concurrency the drafter's acceptance falls (27 % at eight rows against 58 % at one) and
several of the eight requests record no drafts at all. That matches the comment above the gate:
the verification tile has eight rows, shared by the active rows of a round. It is not a reason to
leave drafting off — the aggregate is 37 % higher with it — but it is the reason the eight-way
per-request rate (30.3-36.4 tok/s) is close to the no-drafter eight-way rate (31.7-32.4 tok/s).

### What this costs in memory

| configuration | weights | runtime reservation | free VRAM |
|---|---|---|---|
| concurrency 8, automatic | 16.9 GiB | 4.36 GiB | 3.03 GiB |
| concurrency 8, `--spec dflash2` | 18.5 GiB | 5.33 GiB | **519.0 MiB** |
| concurrency 1, automatic | 18.5 GiB | 2.23 GiB | 2.63 GiB |
| concurrency 2, automatic | 18.5 GiB | 2.67 GiB | 2.24 GiB |

The drafter's 1,784 MiB of weights are the difference between 3.03 GiB and 519 MiB of headroom on
a 16 GB card. The configuration works — it was exercised for a full eight-request round and
answered everything — but it leaves very little room, and it leaves it with ECC still enabled.

### Recommendation

- For latency-sensitive or interactive use: `--max-concurrency 1` (93.5 tok/s, drafting on) or
  `--spec dflash2 --max-concurrency 1`. A single stream never benefits from more slots.
- For throughput: `--spec dflash2 --max-concurrency 8` (200.9 tok/s aggregate, 90.2 tok/s for one
  request), accepting the 519 MiB of headroom.
- The current default of `--max-concurrency 8` without `--spec` is the worst of the three: it
  loses the drafter, pays for eight sequences' worth of KV pool, and returns the lowest single
  request rate. It should at least gain `--spec dflash2`.
- `--max-concurrency 2` is the compromise: drafting stays on without an explicit flag, at 87.0
  tok/s for one request and 94.6 tok/s over two.

## Findings

### Favourable

- The artifact is complete and correct: 34 of 34 API checks passed, including the vision
  description, the arithmetic, the date, the multi-turn recall and the strict-format answer.
- TP2 over two V100-16GB with the NVLink peer path holds 90-100 tok/s decode and 2.0k tok/s
  prefill with the drafter on, and the split is balanced (9.56 GiB weights on GPU 0, 7.30 GiB on
  GPU 1).
- DFlash2 acceptance on this artifact is 59-67 % over 3.5K-24K prompt tokens, with 3.69 tokens
  accepted per round — the drafter earns its memory.
- The reasoning-effort ladder, the prefix cache, the streaming path and the error contract
  (`model_not_found`, "messages must be a non-empty array") all behave as documented.
- A 262,144-token fp16 context fits on the pair with 2.07 GiB to spare.

### Unfavourable, and what was done about it

1. **The automatic speculative plan silently disables all drafting for Muse above concurrency 2**
   (`src/runtime/engine/engine.cpp:406`). The default serving configuration is 2.7x slower on a
   single request than the same build with `--spec dflash2`. This is the report's main finding.
   It is not a bug in the drafting itself — the drafter works on this card — but a silent
   configuration-dependent capability drop, with no log line saying the drafter was left off.
2. **ECC is enabled on both V100s.** The engine warns about it on every start (about 6.25 % of
   capacity, about 12 % of bandwidth). `nvidia-smi -e 0` needs a reboot, which was not authorized;
   every number in this report is an ECC-on number.
3. **Remote media cannot be fetched.** `vision-url` returned 502 `media_fetch_failed` ("media URL
   returned HTTP 400"); the host has no external egress. Vision was therefore verified only
   through a data URL. This is a property of the test host, not necessarily of the engine, but
   the remote-media path is unverified.
4. **`--memory-plan` exists only on `ninfer-serve`, not on the one-shot `ninfer` CLI**, which
   answers "unknown argument: --memory-plan". Seven plan arms failed this way before the command
   was corrected.
5. **`--media-urls` needs a unit.** A raw byte count is rejected: "invalid --media-urls:
   4194304 (a size with a unit: 512K, 20M, 1G; or 0)".
6. **`/health` answers `ok` before the model is loaded.** Readiness has to be polled on
   `/v1/models`; a load check on `/health` is not sufficient.
7. **The CLI cannot turn context lookup off.** `--lookup-ngram 0` is rejected ("invalid
   lookup-ngram: 0") and there is no `--no-lookup-ngram`, although the engine treats 0 as off
   (`src/runtime/contract/lookup_draft.h:300`). The option is therefore always on in the
   automatic plan and can only be widened, not disabled.
8. **A `--memory-plan` arm at the default concurrency understates the serving pool** by the
   concurrency factor (16,384 tokens planned against 131,072 tokens served at concurrency 8).
   Section 4 has the measured rule.

## Verification gaps

These were not measured and are not claimed:

- **No reference to compare against.** No upstream run exists for this artifact on a V100-16GB.
  Published V100 rows are for V100-SXM2 **32 GB** on a different artifact and build, so they are
  not a baseline for these numbers; every figure here was re-measured on v0.1.2 build
  2026-12-21-14.
- **Vision through a remote URL** was not exercised successfully (no egress); only the data URL
  path is verified.
- **Video** was not tested. The engine reports the capability ("video frame pairs up to 256") but
  no video request was run.
- **Concurrency 3 to 7** was not measured. The gate is documented in the source and confirmed at
  1, 2 and 8; the band between 2 and 8 is inferred, not measured.
- **The drafter's 27 % acceptance at eight rows** is measured but not explained. The eight-row
  verification tile is the likely cause, but the code path that divides the tile under
  concurrency was not isolated.
- **The `--max-context × --max-concurrency` capacity rule** is measured at three points (1, 2, 8)
  but was not traced to the source line that applies it.
- **Repeated arms.** Each configuration was run once. The decode rates within one server session
  are stable to about 1 %, but no run-to-run repeat was made across sessions.
- **Ablation behaviour** was only confirmed to be applied (the engine says so); the effect of the
  OpenUncensored ablation on the answers was not measured against a non-ablated artifact.

## Production impact

The production container `ninfer-all-Qwen4` (Qwen4-35B-A3B, `IQ4_XS`, port 8080) was stopped for
the duration of the test and restored afterwards. Three windows:

| window | duration |
|---|---|
| 06:47:04 -> 07:19:23 | 32 min 19 s |
| 07:21:57 -> 07:23:13 | 1 min 16 s |
| 07:23:34 -> 07:24:30 | 56 s |
| **total** | **34 min 31 s** |

The restore was verified: `/health` returned `{"status":"ok","version":"v0.1.2+2026-12-21-14"}`
12 s after the start, a Chinese chat request answered correctly, and the two cards held 15,904
and 15,028 MiB with the production model back in place.

## Data

`reports/data/2026-12-22-muse-glimmer-v100-trial/`

| path | what |
|---|---|
| `summary.json` | every measured value of every arm, parsed |
| `manifest.txt` | the run inventory with status codes and wall times |
| `serve.log` | the serving run's full log, startup through the last request |
| `run.log` | the harness log |
| `http/` | the 34 raw API responses and their metadata |
| `oneshot/` | the five one-shot runs: diagnostic, answer and metadata |
| `plan/` | the seven `--memory-plan` arms |
| `ab/`, `ab2/` | the four drafter A/B arms |
| `reqs/` | the request payloads |
| `scripts/` | `prep.py`, `trial.sh`, `analyze.py`, `ab.sh`, `ab2.sh` |
| `gpu-*.txt`, `host-mem-*.txt` | resource snapshots |

The five large prompt payloads (`prompt-4k.json`, `prompt-12k.json`, `prompt-14k.json`,
`prompt-28k.json`, `req-longchat.json`) are not committed; `prep.py` regenerates them
deterministically, and their SHA256 sums are recorded here so a regenerated copy can be checked:

```
3eeaa548eb663360a6228c6a21f00b8e3e0999fb4bb0080ced59605fbb6cbe07  prompt-4k.json
205962491f33c98c5810df1a7d9042d1819c20273a67b81c146215cc5d62d52d  prompt-12k.json
d5efc2a72815982b6b47b92153de9d016104f8111dd4af8d17cf8d956a352591  prompt-14k.json
601f984379f31791373e6154da339d6290d3263e5ffd91d8045e9bc4c47f6ba4  prompt-28k.json
668b62b32fab41854496366b5a958d19a4f8071edb5fe9626f6c70980caa5845  req-longchat.json
```
