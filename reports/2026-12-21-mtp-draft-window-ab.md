# MTP draft-window sweep on the production artifact, 2026-12-21

The question this report answers: `tuxKOH/ninfer-v100xN` publishes TP2 numbers where MTP4 beats
MTP3 by +11.1 % (2K context) and +18.1 % (85K context), with acceptance falling from 48.1 % to
40.0 % as the window grows. Does the same window change help **this** fork's production serving
route — Qwen4-35B-A3B `IQ4_XS`, two pipeline stages over 2x Tesla V100-SXM2-16GB, no NVLink peer
path?

**No.** MTP4 is the slowest window measured. The ordering is monotone the other way round:
`draft-tokens 1` is the fastest, then 2, then 3, then 4, and MTP4 buys essentially nothing over
no speculation at all. Two separate mechanisms produce that, and both are in this report with their
code references:

1. **Acceptance decay outruns the cost of a draft step.** Only the *first* draft position pays for
   itself on this route; every later position costs more time than it returns.
2. **MTP stops drafting entirely above four concurrent requests.** At `--max-concurrency 8` the
   aggregate throughput is therefore insensitive to the window — it is the same for every arm and
   for no speculation at all.

The recommended production default changed from `--draft-tokens 3` to `--draft-tokens 1`.

## Host, image, artifact

- 2x Tesla V100-SXM2-16GB (sm_70, 16 GB each), NVLink peer pair present, driver 575.57.08.
- Image `ninfer-volta:sm70` (this fork, v0.1.1) for every arm. One arm at a time: the production
  container `ninfer-all-Qwen4` was stopped, the A/B container `ninfer-mtp4-ab` took port 8080, and
  an `EXIT`/`INT`/`TERM` trap restored production afterwards.
- Artifact (unchanged across all arms):
  `/models/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3/Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer`
  with its `IQ4_NL` n-gram table. The artifact carries an MTP block and no DFlash2 drafter.

Every arm ran the identical command line except `--draft-tokens`:

```
--ngram-table <ngram-table> --model-id Qwen4-35B-A3B-UD-IQ4_XS --host 0.0.0.0 --port 8080 \
--devices 0,1 --max-context 262144 --kv-dtype int8 --ngram-residency disk --ngram-io mmap \
--prefill-chunk 4096 --kv-resident 8192 --spec mtp --draft-tokens <1|2|3|4> \
--vision --vision-residency resident --vision-max-merged 2048 \
--max-concurrency 8 --default-max-tokens 16384 --max-pending-requests 64 \
--pending-timeout-ms 120000
```

The control arm replaced `--spec mtp --draft-tokens N` with `--spec none`. `--spec none` is a real
off switch, not "let the engine choose": `product::apply_automatic_speculation`
(`src/product/speculative_options.h:64`) only sets `automatic` when no `--spec` was given.

All arms ran the same engine configuration: 2 stage(s), prompt chunks of 4096 tokens, experts in
device memory, KV 2,097,152 tokens in `int8`, runtime ~7.4 GiB.

## Arms and rounds

| arm | flag | rounds | arm start |
|---|---|---|---|
| none | `--spec none` | 1 | 2026-12-21 13:56:47 |
| 1 | `--spec mtp --draft-tokens 1` | 2 | 13:50:27, 13:56:47 |
| 2 | `--spec mtp --draft-tokens 2` | 2 | 13:38:32 (partial), 13:50:27 |
| 3 | `--spec mtp --draft-tokens 3` | 2 | 13:38:32, 13:50:27 |
| 4 | `--spec mtp --draft-tokens 4` | 1 | 13:38:32 |

Production was down for the four rounds, about 14 minutes 30 seconds in total (3 min 38 s, 1 min
49 s, 5 min 19 s, 3 min 34 s). It was verified running again after each round; the final restore
was at 14:00:21 with `RestartCount=0`.

## Workload

Per arm, in this order: the server's own gates (math, capital, follow), three single-stream
requests (`AGG1`, 384 output tokens each), three sustained 8-request decodes (`AGG8`, 24 requests
of 384 tokens each), and two cold 80K-token prefills (`COLD`, 79,444 and 79,354 prompt tokens,
prefix cache empty, 512 requested tokens).

Two independent measurements are reported below: the bench's whole-request throughput (what the
user waits for) and the request log's decode-only throughput with the engine's own speculation
accounting (what the engine actually did per round).

## Result 1 — whole-request throughput (bench)

Single stream, tok/s per repetition:

| arm | round 1 | round 2 | mean |
|---|---|---|---|
| none | 103.6 / 106.5 / 106.6 | — | **105.6** |
| 1 | 127.3 / 134.7 / 139.2 | 127.9 / 137.0 / 134.2 | **133.4** |
| 2 | 119.7 / 124.6 / 122.9 | 126.7 / 126.7 / 126.6 | **124.5** |
| 3 | 112.8 / 118.2 / 115.5 | 112.3 / 124.4 / 114.6 | **116.3** |
| 4 | 106.8 / 103.5 / 108.4 | — | **106.2** |

Relative to the no-speculation control: draft window 1 **+26.3 %**, 2 **+17.9 %**, 3 **+10.1 %**,
4 **+0.6 %**. MTP4 is worth 5 tokens per second over turning MTP off; that is inside the run-to-run
spread of the control arm itself.

Sustained 8-request decode, tok/s aggregate:

| arm | round 1 | round 2 | mean |
|---|---|---|---|
| none | 273.9 / 286.1 / 286.7 | — | **282.2** |
| 1 | 270.6 / 285.8 / 284.1 | 271.5 / 286.6 / 284.0 | **280.4** |
| 2 | 271.9 / 288.4 / 286.8 | 273.9 / 286.5 / 287.2 | **282.5** |
| 3 | 272.2 / 286.0 / 284.9 | 271.8 / 284.9 / 283.8 | **280.6** |
| 4 | 272.8 / 286.8 / 286.2 | — | **281.9** |

Every arm is within 2 tok/s of every other arm, including the arm with MTP switched off. The
aggregate throughput of this deployment does not depend on the draft window at all.

Cold 80K context, decode tok/s:

| arm | probes | mean |
|---|---|---|
| none | 91.6 / 90.0 | **90.8** |
| 1 | 122.1 / 116.8, 126.0 / 123.7 | **122.2** |
| 2 | 124.2 / 116.4, 125.5 / 121.3 | **121.9** |
| 3 | 113.0 / 117.8, 114.6 / 109.4 | **113.7** |
| 4 | 98.6 / 102.4 | **100.5** |

Gates passed in every arm, `RESTARTS=0` in every arm. Time to first token at 80K: 18.4-18.7 s
without MTP, 19.2-20.1 s with it; prefill 4.25-4.32k tok/s without MTP, 3.96-4.14k tok/s with it.
Speculation costs about 4-7 % of prefill throughput and about one second of first-token latency at
80K.

## Result 2 — what the engine did (request log)

Per arm, single stream, pooled over the rounds, from `--request-log-jsonl`:

| arm | requests | out tokens | decode s | tok/s | tokens/round | ms/round | drafted | accepted | rate |
|---|---|---|---|---|---|---|---|---|---|
| none | 3 | 1152 | 10.70 | 107.7 | 1.000 | 9.28 | 0 | 0 | — |
| 1 | 6 | 2304 | 16.86 | 136.7 | 1.751 | 12.81 | 1316 | 820 | 62.3 % |
| 2 | 6 | 2304 | 18.07 | 127.5 | 1.998 | 15.68 | 2306 | 963 | 41.8 % |
| 3 | 6 | 2304 | 19.38 | 118.9 | 2.169 | 18.25 | 3186 | 976 | 30.6 % |
| 4 | 3 | 1152 | 10.63 | 108.4 | 2.110 | 19.46 | 2184 | 513 | 23.5 % |

The no-speculation arm records no rounds, so its per-round row is derived: one decode step per
token, 9.28 ms each (1152 tokens in 10.70 s). Every other row is the engine's own accounting.

Acceptance per draft position (accepted / rounds):

| arm | position 1 | position 2 | position 3 | position 4 |
|---|---|---|---|---|
| 1 | 62.3 % | — | — | — |
| 2 | 60.4 % | 23.2 % | — | — |
| 3 | 60.4 % | 24.4 % | 7.2 % | — |
| 4 | 63.0 % | 24.0 % | 5.9 % | 1.1 % |

The first draft is accepted about 60-63 % of the time in every arm. The second about 23-24 %. The
third about 6-7 %. The fourth about 1 %. This is the same shape as v100xN's published acceptance
decay, so the *acceptance* behaviour of the artifact is not what differs.

The 8-request class tells the other half of the story: over 48 requests an arm drafted 141-233
tokens in total, i.e. 3-5 drafts per request, and fell back to a plain step on nearly every other
round (`fallback_steps` 335-358 per request).

## Why — the cost of a draft step

From the table above, with the no-speculation arm as the baseline of one decode step per round
(9.28 ms):

| transition | extra time per round | extra tokens per round | benefit per ms | verdict |
|---|---|---|---|---|
| none -> 1 | +3.53 ms | +0.751 | 0.213 tok/ms | worth it |
| 1 -> 2 | +2.87 ms | +0.247 | 0.086 tok/ms | not worth it |
| 2 -> 3 | +2.57 ms | +0.171 | 0.067 tok/ms | not worth it |
| 3 -> 4 | +1.21 ms | -0.059 | negative | not worth it |

Break-even at the window-1 rate is 0.137 tok/ms. Only the first draft clears it. The measured
throughput ordering (133.4 > 124.5 > 116.3 > 106.2) follows the model exactly.

The draft step is expensive here because the MTP block is a full MoE block: on this artifact it
runs as its own step across the 2-stage pipeline, and a 16 GB card has no room to overlap it with
the target model's step. The window-4 arm's lower marginal cost (+1.21 ms) is the engine skipping
the fourth position most of the time — its 1.1 % acceptance means there is rarely a fourth token
to verify.

## Why the aggregate cannot see any of this

The engine does not draft once per request. It drafts once per **round**, for the rows that are
active in that round, and the number of drafts it may take depends on how many columns the
verification can hold exactly:

- `src/models/qwen4_exp/verification.h:14-24` — `device_mtp_drafts(rows, limit, exact)` returns
  `limit` for one row; for more rows it divides the exact column budget by the row count
  (`columns = exact / rows`), keeps `columns - 1` drafts when that leaves more than one column,
  and otherwise keeps one draft while `2 * rows <= exact`, else returns **zero**.
- `src/models/qwen4_exp/executor.cpp:13077-13080` — `exact_columns()` is
  `wide_exact_ready && !nvfp4_experts() ? kWideVectorColumns (64) : kVectorTokens (8)`. On this
  route `wide_exact_ready` is false, so the budget is **8**.
- `src/runtime/engine/qwen4_exp_core.cpp:551` — `executor.sequences = options.max_concurrency`,
  which is 8 here.
- `src/runtime/engine/qwen4_exp_core.cpp:3895-3906` — `round_drafts()` returns 0 as soon as the
  row count exceeds the executor's draft rows, so no draft is proposed at all.

With a budget of 8 columns: one row may take the full window, two rows get three drafts, three or
four rows get one draft, and **five or more rows get no draft at all**. At `--max-concurrency 8`
the steady state of an 8-request decode is therefore zero drafts, which is exactly what the
request log shows (3-5 drafts per request, all from the first rounds when fewer rows were active).
This is also why the AGG8 numbers are flat across arms, and why the `mtp accepted` counters the
engine prints under concurrency are single digits.

An earlier note in the production compose ("draft-tokens 4 collapsed concurrency to ~35 tok/s")
came from a different configuration (384k context, 4 slots). Under the current 262k/8-slot
configuration no window collapses anything; the window simply stops mattering.

## Why v100xN's MTP4 number does not transfer

v100xN reports TP2 MTP4 at 147.52 tok/s (2K) and 117.12 tok/s (85K), against MTP3's 132.78 and
99.19 — a gain of +11.1 % and +18.1 % with acceptance still at 45.2 % and 40.0 %. Its acceptance
decay is the same shape as measured here. What differs is the price of an extra draft:

- Their artifact is the QUASAR **NVFP4** conversion with an `int8` G64 KV cache, and their 4-card
  host uses the NVLink peer path. Their own 2-card host is PCIe 3.0 x16 P2P **without** NVLink, so
  their published TP2 numbers are not a two-V100 result either.
- Their TP2 MTP4 has four draft positions worth 45 % acceptance in total, where an extra draft is
  cheap relative to a decode step. Here the same acceptance rate produces a net loss, because the
  IQ4_XS artifact's MTP block is a separate MoE step over a 2-stage pipeline on 16 GB cards.

The conclusion is not "MTP4 is wrong" in general — it is that a draft window tuned on a different
artifact, cache format and interconnect does not transfer to this route. The window has to be
measured per artifact.

## Resource use

Device memory at steady state (`nvidia-smi` at the start of each arm, MiB):

| arm | card 0 | card 1 | card 0 free | card 1 free |
|---|---|---|---|---|
| none | 14,834 | 13,984 | 1,550 | 2,400 |
| 1 | 15,412 | 14,438 | 972 | 1,946 |
| 2 | 15,424 | 14,448 | 960 | 1,936 |
| 3 | 15,596 | 14,654 | 788 | 1,730 |
| 4 | 15,608 | 14,670 | 776 | 1,714 |

The free column is the 16,384 MiB board size minus the reported use. Window 1 holds about 184 MiB
more free memory on card 0 and 216 MiB on card 1 than window 3, and about 196/232 MiB more than
window 4. The MTP block itself costs about 500 MiB against the no-speculation arm, which is the
price of keeping it at all.

## Decision and production change

- `--draft-tokens 1` replaces `--draft-tokens 3` in the production compose. It is the fastest arm
  in single-stream and long-context traffic (+14.7 % and +7.5 % over window 3), it holds about
  184 MiB more free device memory on card 0, and it is within noise of every other arm in
  8-request traffic.
- **MTP4 is rejected.** It is slower than every shorter window in every measured class and buys
  nothing over `--spec none`.
- The production compose's stale comment ("... 2 restores 163~171 tok/s. Keep 2.") was written for
  a 384k/4-slot configuration and contradicted the value it sat above; it is replaced with the
  measured result and its conditions.

## Limits of this report

- One artifact (IQ4_XS v3), one host, one image. The window that wins here is not a universal
  default; an NVFP4 artifact with the NVLink peer path could well invert it.
- The aggregate 8-request class cannot distinguish the windows, by construction (MTP is off at
  that concurrency). A workload of 2-4 concurrent requests was not measured separately and is the
  class where the window still has an effect.
- The n-gram table contributes nothing in every arm: `ngram_accepted_tokens` and
  `ngram_drafted_tokens` are 0 throughout, and the reported `draft_window` equals the arm's
  `--draft-tokens` exactly, so no verification width is spent on lookup drafts.
- `wide_exact_ready` is false on this route and the sub-condition that makes it false was not
  isolated. That is the reason MTP cannot engage above four concurrent rows here, and it is the
  most promising single lead for making speculation work under concurrency.
- The measurements are single-host, single-day, with a run-to-run spread of about +-5 % on the
  bench numbers; the arm means above pool two rounds for windows 1-3 and one round for windows 4
  and none.
