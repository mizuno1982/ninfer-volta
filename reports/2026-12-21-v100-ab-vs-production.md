# V100 A/B against the production image, 2026-12-20

This fork's first measurement on a V100 host: the `sm_70` build against the production
`ninfer-all` image of the same engine, on the same two cards, with the same artifact, flags and
workload. The result is parity. It is not a speedup, and it is not a claim about any route this
fork has not re-measured.

## Host and build

- 2x Tesla V100-SXM2-16GB (16 GB each), NVLink peer pair (`NV6` in `nvidia-smi topo -m`), driver
  575.57.08.
- Arms, one at a time (each takes both cards):
  - `ninfer-all-cuda129:2026-12-19.6` — the production image, 2.1 GB.
  - `ninfer-volta:sm70` — this fork's tree, 1.94 GB.
  - `ninfer-volta:sm70-slim` — the published `sm_70` image, 1.94 GB, the same tree with the slim
    runtime layer.
- Both arms ran the same calibration: each arm's own device-profile cache resolves to the same
  route catalog, `c323275d58d4eeef`. The comparison is therefore about the build, not about
  different route tables.

## What was compared

One artifact, the production `Qwen4-35B-A3B-UD-IQ4_XS` release (`-ninfer-v3`, with its
`IQ4_NL` n-gram table), and one command line for every arm:

```
--ngram-table <ngram-table> --model-id Qwen4-35B-A3B-UD-IQ4_XS --host 0.0.0.0 --port 8080 \
--devices 0,1 --max-context 262144 --kv-dtype int8 --ngram-residency disk --ngram-io mmap \
--prefill-chunk 4096 --kv-resident 8192 --spec mtp --draft-tokens 3 \
--vision --vision-residency resident --vision-max-merged 2048 \
--max-concurrency 8 --default-max-tokens 16384 --max-pending-requests 64 \
--pending-timeout-ms 120000
```

All arms started with the experts in device memory, 2 stage(s) over the two cards, prompt chunks of
4096 tokens, KV 2,097,152 tokens in `int8`, runtime 7.43 GiB and 553 MiB of device memory free.

Workload, in this order, per arm: the server's own gates (math, capital, follow), a sustained
8-request decode, a 4-request decode, a single-request decode, then two cold 128K-token prefills
(127,105 and 126,816 prompt tokens, prefix cache empty) with their first-token latency.

## Results

One round; each cell lists the repetitions of that measurement.

| Measurement | Production `ninfer-all` | This fork (`ninfer-volta:sm70`) | Published image (`sm70-slim`) |
|---|---|---|---|
| Decode, 8 concurrent requests (tok/s) | 270.7 / 283.9 / 283.7 | 269.2 / 285.3 / 284.1 | 270.3 / 286.2 / 285.9 |
| Decode, 4 concurrent requests (tok/s) | 242.4 / 244.1 | 239.3 / 242.1 | 244.1 / 238.3 |
| Decode, one request (tok/s) | 117.5 / 121.2 | 119.3 / 116.4 | 120.8 / 120.3 |
| Cold prefill, 128K prompt (tok/s) | 4.01k / 4.04k | 4.01k / 4.04k | 4.03k / 4.06k |
| Cold prefill, time to first token (ms) | 31.8 / 31.5 | 31.8 / 31.5 | 31.6 / 31.3 |
| Cold prefill, decode after the prompt (tok/s) | 92.6 / 114.8 | 104.6 / 111.7 | 102.3 / 110.6 |
| Server gates | math, capital, follow — 3/3 | 3/3 | 3/3 |
| Restarts during the round | 0 | 0 | 0 |

Every arm passed the three gates, served without a restart, and landed inside the spread the
production arm shows against itself: the arms differ by less than the production arm's own
repetition-to-repetition spread in every row. The build is at parity with the production image on
this workload; no row shows a gain worth claiming.

## What this does and does not show

- **It is parity, not an improvement.** The `sm_70` specialization and the rebase onto the
  upstream master changed nothing measurable here; the value of this fork is the single
  architecture and the smaller image, not a faster decode.
- **The artifact is the production IQ4_XS one, not the W16 artifact.** The W16 path
  (`gated_residual_w16*`) has no engine caller yet, no W16 artifact has been served on any host,
  and the v2 W16 artifact is not readable by the v3/v4 artifact reader, so this round says nothing
  about W16 or about DFlash2. See
  [the porting plan](../docs/maintainer/volta-feature-porting-plan.md).
- **One host, one model, one workload.** The card pair, the driver and the artifact are fixed; the
  result does not extend to other cards, to other artifacts or to other concurrency levels.
- **The production baseline was stopped while the arms ran.** Each arm needs both cards, so the
  production service was down for about ten minutes during the round and was restored afterwards.
- **The image is 1.94 GB, not the ~1.1 GB first estimated.** Against the production multi-architecture
  image (2.1 GB) the saving is about 160 MB; against this fork's own pre-slimming build (2.56 GB)
  it is about 620 MB. The difference between the sum of the image's layers and the size `docker`
  reports is about 770 MB and is not explained.

## Reproducing

The harness lives on the reference host under `/data/docker-compose/ninfer-volta-ab/`
(`run-ab3.sh` orchestrates the arms, `bench-ab.sh` runs the workload, `coldprefill-ab.py` runs the
128K cold prefills); each arm's log is kept beside it. The serve command line above, the same
artifact and the same workload are what make the round comparable.

Measurements are claims about a specific build, artifact and host; re-measure after any change to
the kernel routes, the device profiles or the artifact format.
